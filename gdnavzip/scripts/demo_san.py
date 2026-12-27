#!/usr/bin/env python3
"""
Scene Aided Navigation (SAN) Demonstration Script.

Run SAN on UAV-VisLoc dataset photos to estimate position by matching
drone camera views against reference satellite imagery.

Uses disjoint calibration/evaluation frames, integrity checks, and adaptive retries:
low-yield runs expand heading coverage, use full-resolution photos, and raise the
keypoint budget for sparse scenes.

Dataset root: C:\\Downloads\\Programming\\Datasets\\UAV_VisLoc_dataset
DEM directory: C:\\Downloads\\Programming\\Datasets\\DEM

QUICK COMMANDS (copy-paste from C:\\Downloads\\Programming\\Projects\\gdnav):

  # 1. Verify CUDA is available
  python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

  # 2. Site 03 - held-out evaluation at full resolution
  python scripts/demo_san.py --site 03 --matcher lightglue --device cuda --out results_san_v3 --n-calib 60 --n-eval 40 --calib-reduce 4 --reduce 1 --map-gsd 1.0

  # 3. Site 09 - mosaic four adjacent map tiles; 1 m/px limits memory
  python scripts/demo_san.py --site 09 --matcher lightglue --device cuda --out results_san_v3 --n-calib 60 --n-eval 40 --calib-reduce 4 --reduce 1 --map-gsd 1.0

  # 4. Evaluate every available non-calibration photo (still uses a held-out split)
  python scripts/demo_san.py --site 03 --matcher lightglue --device cuda --out results_san_v3 --n-calib 60 --n-eval 1000 --calib-reduce 4 --reduce 1 --map-gsd 1.0

  # 5. Supply a wider custom reference map for a narrow-footprint site
  python scripts/demo_san.py --site 07 --matcher lightglue --device cuda --out results_san_v3 --reference-map "C:\\path\\to\\wide_reference.tif" --n-calib 20 --n-eval 8 --calib-reduce 1 --reduce 1

Output files per site (in --out directory):
  - visloc_siteXX_san.md   Markdown report (for faculty proposal / DRDO submission)
  - visloc_siteXX_san.png  Error distribution + fix locations on satellite map
  - visloc_siteXX_san.csv  Per-photo match, ambiguity, integrity, and temporal diagnostics
  - visloc_siteXX_san_run.json  Reproducible configuration, indices, calibration, and summary
  - cache/                 Resampled satellite map (reused across runs for speed)
"""


from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gdnav.visloc import load_site
from gdnav.visloc_eval import calibrate, evaluate_san, make_matcher, summarise_records, textured_idx
from gdnav.visloc_eval import DEFAULT_K_GRID, _spread_idx
from gdnav.dem import DEM, find_dem_tile_for_points
from gdnav.visloc import attach_dem as attach_dem_fn, choose_agl_mode
from gdnav.san import SceneLocalizer, OpenCVMatcher
from gdnav.visloc import read_drone_gray


# ──────────────────────────────────────────────────────────────────
# Heading hypothesis generators
# ──────────────────────────────────────────────────────────────────
def heading_hypotheses(base_deg: float, n: int = 12) -> list[float]:
    """Return `n` heading hypotheses centered on `base_deg`.

    n=12: every 30 degrees around the circle.
    n=24: every 15 degrees.
    """
    step = 360.0 / n
    return [(base_deg + k * step) % 360.0 for k in range(n)]


def apply_temporal_gate(records, max_speed_mps: float = 45.0, slack_m: float = 30.0):
    """Reject isolated fixes that imply an implausible jump between adjacent frames.

    This is an integrity check, not a smoother: it only rejects the weaker endpoint of
    a jump beyond the configured UAV speed bound. It uses timestamps and fix quality,
    never recorded position labels.
    """
    if max_speed_mps <= 0.0:
        return records
    valid = [i for i, r in enumerate(records) if r.get("ok") and r.get("loc_pos") is not None]
    rejected = set()
    for left_i, right_i in zip(valid, valid[1:]):
        left, right = records[left_i], records[right_i]
        dt = float(right.get("time_s", 0.0) - left.get("time_s", 0.0))
        if dt <= 0.0:
            continue
        jump = float(np.linalg.norm(np.asarray(right["loc_pos"]) - np.asarray(left["loc_pos"])))
        allowed = max_speed_mps * dt + slack_m
        if jump <= allowed:
            continue

        # Prefer retaining the candidate with stronger local evidence and smaller
        # innovation to the INS/GNSS prior. If indistinguishable, reject both.
        q_left = (left.get("innovation_m", float("inf")),
                  -left.get("inliers", 0), -left.get("inlier_ratio", 0.0),
                  -left.get("inlier_coverage", 0.0))
        q_right = (right.get("innovation_m", float("inf")),
                   -right.get("inliers", 0), -right.get("inlier_ratio", 0.0),
                   -right.get("inlier_coverage", 0.0))
        if q_left < q_right:
            rejected.add(right_i)
        elif q_right < q_left:
            rejected.add(left_i)
        else:
            rejected.update((left_i, right_i))

        for idx in (left_i, right_i):
            records[idx]["temporal_jump_m"] = jump
            records[idx]["temporal_limit_m"] = allowed

    for i in rejected:
        records[i]["ok"] = False
        records[i]["temporal_rejected"] = True
        records[i]["reason"] = "temporal jump / weaker candidate"
    return records


def choose_unambiguous_candidate(candidates, min_separation_m: float = 20.0,
                                 ambiguity_margin: float = 0.15):
    """Return the best candidate only when no similarly strong distant solution exists."""
    if not candidates:
        return None, False

    def score(candidate):
        fix = candidate["fix"]
        reproj = max(0.0, float(fix.median_reproj_px))
        return (fix.n_inliers * (0.5 + fix.inlier_ratio) *
                (0.5 + min(1.0, fix.inlier_coverage)) / (1.0 + reproj))

    ranked = sorted(candidates, key=score, reverse=True)
    best = ranked[0]
    best_score = score(best)
    best_pos = np.asarray(best["fix"].position, dtype=float)
    for other in ranked[1:]:
        separation = float(np.linalg.norm(np.asarray(other["fix"].position, dtype=float) - best_pos))
        if separation >= min_separation_m and score(other) >= best_score * (1.0 - ambiguity_margin):
            return best, True
    return best, False


def calibration_eval_split(site, n_calib: int, n_eval: int, allow_overlap: bool = False):
    """Select deterministic, disjoint textured calibration and spread evaluation frames.

    For very short flights, preserve a 50/50 split rather than silently calibrating and
    evaluating on the same images. The effective counts are returned for logging.
    """
    n_total = len(site)
    if n_total < 4:
        raise ValueError(f"need at least 4 photos for a calibration/evaluation split, got {n_total}")
    col, row = site.ref.enu_to_pix(site.pos[:, 0], site.pos[:, 1])
    eligible = np.flatnonzero((col >= 0) & (col < site.ref.image.shape[1]) &
                              (row >= 0) & (row < site.ref.image.shape[0]))
    if len(eligible) < 4:
        raise ValueError(f"only {len(eligible)} photo centres lie inside the reference map")

    n_total = len(eligible)
    if allow_overlap:
        eval_count = min(max(1, int(n_eval)), n_total)
        eval_idx = eligible[_spread_idx(n_total, eval_count)]
        calib_count = min(max(1, int(n_calib)), n_total)
        calib_idx = textured_idx(site, calib_count, candidates=eligible)
        return calib_idx, eval_idx

    # Reserve calibration frames when the requested evaluation set is the whole site
    # or the requested counts exceed the available photos.
    if int(n_eval) >= n_total or int(n_calib) + int(n_eval) > n_total:
        calib_count = min(max(3, int(n_calib)), max(3, n_total // 2), n_total - 1)
        eval_count = min(max(1, int(n_eval)), n_total - calib_count)
    else:
        eval_count = max(1, int(n_eval))
        calib_count = min(max(3, int(n_calib)), n_total - eval_count)

    eval_idx = eligible[_spread_idx(n_total, eval_count)]
    candidates = np.setdiff1d(eligible, eval_idx, assume_unique=True)
    if len(candidates) < 3:
        raise ValueError("not enough non-evaluation photos for calibration; reduce --n-eval")
    calib_idx = textured_idx(site, min(calib_count, len(candidates)), candidates=candidates)
    return calib_idx, eval_idx


def write_failure_report(out_dir: str, site_id: str, stage: str, detail: str) -> str:
    """Leave an explicit per-site status report instead of silently omitting failures."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"visloc_site{site_id}_san.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# SAN on real UAV-VisLoc photos - site {site_id}\n\n")
        f.write(f"- status: failed during {stage}\n")
        f.write(f"- detail: {detail.replace(chr(10), ' ')}\n")
    return path


def json_safe(value):
    """Convert numpy values and non-finite floats to strict-JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ──────────────────────────────────────────────────────────────────
# Evaluation with heading retry
# ──────────────────────────────────────────────────────────────────
def evaluate_with_retry(
    site, cal, matcher_name, device, n_frames, reduce, prior_std, radius,
    max_scale_dev, max_rot_deg, min_success_rate=0.4, max_retries=2,
    base_headings: list[int] | None = None, min_inlier_ratio=0.03,
    min_spatial_coverage=0.005, prior_innovation_sigma=3.5,
    temporal_max_speed=45.0, temporal_slack=30.0, initial_heading_count=7,
    ambiguity_margin=0.15, ambiguity_distance_m=20.0, keypoints=4096,
):
    """Run SAN evaluation with adaptive retry.

    If success rate < min_success_rate, retry with:
      - Retry 1: 12 heading hypotheses + reduce=1 (full resolution)
      - Retry 2: 24 heading hypotheses + reduce=1, looser scale/rot limits

    Returns (best_records, summary_dict, retry_count).
    """
    if base_headings is None:
        base_headings = [int(i) for i in _spread_idx(len(site), n_frames)]

    # Keep the simulated INS/GNSS prior identical across baseline and retries so a
    # retry comparison measures matcher parameters, not a luckier random perturbation.
    prior_rng = np.random.default_rng(1)
    prior_noise = {int(i): prior_rng.normal(0, prior_std, 2) for i in base_headings}

    def run_eval(reduce_val, n_headings, scale_dev, rot_deg, keypoint_count):
        """Run one evaluation pass and return records."""
        eval_matcher = make_matcher(matcher_name, keypoints=keypoint_count, device=device)
        loc = SceneLocalizer(
            site.ref, matcher=eval_matcher, min_inliers=8,
            max_scale_dev=scale_dev, max_rot_deg=rot_deg,
            min_inlier_ratio=min_inlier_ratio,
            min_inlier_coverage=min_spatial_coverage,
        )

        records = []
        for i in base_headings:
            i = int(i)
            frame = read_drone_gray(site.paths[i], reduce_val)
            hd_deg = cal.heading_deg(site, i)
            off = cal.offset_vector(hd_deg)
            prior = site.pos[i] + off + prior_noise[i]
            g = cal.k_gsd * site.agl()[i] * reduce_val

            hyps = heading_hypotheses(hd_deg, n=n_headings)

            accepted_candidates = []
            best_reason = ""
            rejected_prior = 0
            max_innovation = max(10.0, prior_innovation_sigma * prior_std)
            for hyp in hyps:
                fix = loc.localize(frame, g, np.radians(hyp), prior, radius)
                if fix is None:
                    best_reason = loc.last_reason
                    continue
                candidate_tilt = (site.tilt_disp(i, hyp + fix.rotation_deg)
                                  if cal.tilt else np.zeros(2))
                innovation = float(np.linalg.norm(fix.position - candidate_tilt - prior))
                if innovation > max_innovation:
                    rejected_prior += 1
                    best_reason = f"prior innovation {innovation:.0f} m > {max_innovation:.0f} m"
                    continue
                accepted_candidates.append(dict(fix=fix, innovation_m=innovation,
                                                heading=hyp, tilt=candidate_tilt))

            best_candidate, ambiguous = choose_unambiguous_candidate(
                accepted_candidates, min_separation_m=ambiguity_distance_m,
                ambiguity_margin=ambiguity_margin)
            best_fix = best_candidate["fix"] if best_candidate else None
            if best_fix is not None:
                best_reason = "ambiguous competing locations" if ambiguous else "ok"

            rec = dict(
                i=i, true=site.pos[i],
                time_s=float(site.t[i]),
                keypoints=keypoint_count,
                prior_err=float(np.hypot(*(prior - off - site.pos[i]))),
                ok=best_fix is not None and not ambiguous, raw_ok=best_fix is not None,
                ambiguous=bool(ambiguous), reason=best_reason, prior_rejections=rejected_prior,
                ambiguity_candidates=len(accepted_candidates),
            )
            if best_fix is not None:
                best_tilt = best_candidate["tilt"]
                rec.update(
                    err=float(np.hypot(*(best_fix.position - best_tilt - off - site.pos[i]))),
                    raw_err=float(np.hypot(*(best_fix.position - site.pos[i]))),
                    d=best_fix.position - site.pos[i], heading=best_candidate["heading"], tilt=best_tilt,
                    inliers=best_fix.n_inliers, scale=best_fix.scale,
                    rot=best_fix.rotation_deg, sigma=best_fix.sigma,
                    inlier_ratio=best_fix.inlier_ratio,
                    inlier_coverage=best_fix.inlier_coverage,
                    median_reproj_px=best_fix.median_reproj_px,
                    innovation_m=best_candidate["innovation_m"],
                )
                if not ambiguous:
                    rec["loc_pos"] = best_fix.position - best_tilt - off
            records.append(rec)

        return apply_temporal_gate(records, temporal_max_speed, temporal_slack)

    # ── Pass 1: initial parameters ────────────────────────────────
    records = run_eval(
        reduce_val=reduce, n_headings=initial_heading_count,
        scale_dev=max_scale_dev, rot_deg=max_rot_deg, keypoint_count=keypoints,
    )
    s = summarise_records(records, wrong_m=60.0)
    retry_count = 0

    # ── Adaptive retries ──────────────────────────────────────────
    while s["success_rate"] < min_success_rate and retry_count < max_retries:
        retry_count += 1
        print(f"    Success rate {100*s['success_rate']:.0f}% below "
              f"{100*min_success_rate:.0f}% threshold; retry {retry_count}/{max_retries} ...")

        if retry_count == 1:
            # Retry 1: 12 headings + full resolution
            print(f"    -> 12 heading hypotheses + reduce=1 (full resolution)")
            new_records = run_eval(
                reduce_val=1, n_headings=12,
                scale_dev=max_scale_dev, rot_deg=max_rot_deg,
                keypoint_count=keypoints,
            )
        else:
            # Retry 2: full heading sweep, more keypoints for sparse scenes, and looser geometry.
            retry_keypoints = max(keypoints, min(8192, keypoints * 2))
            print(f"    -> 24 heading hypotheses + reduce=1 + keypoints={retry_keypoints}")
            new_records = run_eval(
                reduce_val=1, n_headings=24,
                scale_dev=max(0.8, max_scale_dev * 2),
                rot_deg=max(45.0, max_rot_deg * 1.5),
                keypoint_count=retry_keypoints,
            )

        new_s = summarise_records(new_records, wrong_m=60.0)
        if new_s["success_rate"] > s["success_rate"]:
            records = new_records
            s = new_s
            print(f"    [OK] Retry {retry_count} improved: "
                  f"{100*s['success_rate']:.0f}% fixes, median error {s['median_err_m']:.1f} m")
        else:
            print(f"    [INFO] Retry {retry_count} did not improve "
                  f"({100*new_s['success_rate']:.0f}% vs {100*s['success_rate']:.0f}%); keeping earlier result.")

    return records, s, retry_count


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="SAN: Scene Aided Navigation on UAV-VisLoc photos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--site", type=str, default="01",
        help="Site ID (01-11). Default 01 (flat/textured, easiest)."
    )
    ap.add_argument(
        "--all-sites", action="store_true",
        help="Run on all 11 sites sequentially."
    )
    ap.add_argument(
        "--matcher", type=str, default="lightglue",
        choices=["sift", "lightglue"],
        help="Matcher: lightglue (default, much more robust on real data) "
             "or sift (CPU-only baseline)."
    )
    ap.add_argument(
        "--map-gsd", type=float, default=0.5,
        help="Satellite map GSD in metres/pixel. 0.5 works well for UAV-VisLoc."
    )
    ap.add_argument(
        "--dem", type=str, default=None,
        help="Path to Copernicus DEM tile (.tif) for height-above-ground. "
             "Auto-selected by site if not given."
    )
    ap.add_argument(
        "--keypoints", type=int, default=4096,
        help="Maximum matcher keypoints per image (try 8192 for sparse scenes; costs memory/time)."
    )
    ap.add_argument(
        "--reference-map", nargs="+", default=None, metavar="TIF",
        help="Override the dataset satellite reference with one georeferenced GeoTIFF or a list of adjacent tiles."
    )
    ap.add_argument(
        "--out", type=str, default="results",
        help="Output directory for results Markdown and plots."
    )
    ap.add_argument(
        "--n-calib", type=int, default=60,
        help="Maximum calibration photos (default 60); calibration frames are held out from evaluation."
    )
    ap.add_argument(
        "--calib-reduce", type=int, default=4, choices=[1, 2, 4, 8],
        help="Calibration photo downscale factor (1=full resolution; default 4 for speed)."
    )
    ap.add_argument(
        "--calib-prior-std", type=float, default=40.0,
        help="Calibration prior uncertainty in metres (lower this only when the map footprint is narrow)."
    )
    ap.add_argument(
        "--calib-radius", type=float, default=250.0,
        help="Calibration map search radius in metres."
    )
    ap.add_argument(
        "--calib-accept-m", type=float, default=80.0,
        help="Maximum calibration residual accepted in metres."
    )
    ap.add_argument(
        "--allow-overlap", action="store_true",
        help="Allow calibration and evaluation to use some of the same photos (exploratory only)."
    )
    ap.add_argument(
        "--n-eval", type=int, default=40,
        help="Number of photos to evaluate SAN on."
    )
    ap.add_argument(
        "--prior-std", type=float, default=50.0,
        help="1-sigma of the wrong starting position [m]."
    )
    ap.add_argument(
        "--radius", type=float, default=150.0,
        help="Search radius around the prior [m]."
    )
    ap.add_argument(
        "--reduce", type=int, default=2,
        choices=[1, 2, 4, 8],
        help="Decode photos at 1/reduce size (1=full, 2, 4, 8)."
    )
    ap.add_argument(
        "--headings", type=int, default=7,
        help="Number of heading hypotheses per photo (7 = calibrated + ±10/20/30, "
             "12 = every 30 deg, 24 = every 15 deg)."
    )
    ap.add_argument(
        "--max-scale-dev", type=float, default=0.5,
        help="Max scale deviation from 1.0 accepted during matching (0.5 = ±50%%)."
    )
    ap.add_argument(
        "--max-rot-deg", type=float, default=30.0,
        help="Max rotation error in degrees accepted during matching."
    )
    ap.add_argument(
        "--min-success-rate", type=float, default=0.4,
        help="If localization success rate is below this, auto-retry with "
             "more headings and full resolution."
    )
    ap.add_argument(
        "--max-retries", type=int, default=2,
        help="Maximum number of adaptive retries when success rate is low."
    )
    ap.add_argument(
        "--min-inlier-ratio", type=float, default=0.03,
        help="Reject geometrically fitted locks with a lower RANSAC inlier ratio."
    )
    ap.add_argument(
        "--min-spatial-coverage", type=float, default=0.005,
        help="Reject locks whose inlier convex hull covers less than this fraction of the query image."
    )
    ap.add_argument(
        "--ambiguity-margin", type=float, default=0.15,
        help="Reject a lock if a spatially separated heading solution scores within this fraction of the best."
    )
    ap.add_argument(
        "--ambiguity-distance", type=float, default=20.0,
        help="Minimum position separation in metres for competing heading solutions to count as ambiguous."
    )
    ap.add_argument(
        "--prior-innovation-sigma", type=float, default=3.5,
        help="Reject fixes more than this many prior standard deviations from the corrected prior."
    )
    ap.add_argument(
        "--temporal-max-speed", type=float, default=45.0,
        help="Maximum plausible speed between consecutive fixes [m/s]; use 0 to disable the temporal gate."
    )
    ap.add_argument(
        "--temporal-slack", type=float, default=30.0,
        help="Allow this additional displacement beyond max-speed times elapsed time [m]."
    )
    ap.add_argument(
        "--no-tilt", action="store_true",
        help="Do not correct for camera tilt during evaluation."
    )
    ap.add_argument(
        "--device", type=str, default=None,
        help="Compute device for LightGlue (default: auto-detect CUDA if available)."
    )
    args = ap.parse_args()
    if args.all_sites and args.reference_map:
        ap.error("--reference-map is a per-site override; use it together with --site, not --all-sites")
    if not 0.0 <= args.ambiguity_margin < 1.0:
        ap.error("--ambiguity-margin must be in [0, 1)")
    if args.ambiguity_distance < 0.0:
        ap.error("--ambiguity-distance must be non-negative")
    if not 0.0 <= args.min_inlier_ratio <= 1.0:
        ap.error("--min-inlier-ratio must be between 0 and 1")
    if not 0.0 <= args.min_spatial_coverage <= 1.0:
        ap.error("--min-spatial-coverage must be between 0 and 1")
    if args.n_calib < 1 or args.n_eval < 1:
        ap.error("--n-calib and --n-eval must be positive")
    if args.headings < 1 or args.keypoints < 1:
        ap.error("--headings and --keypoints must be positive")
    if args.radius <= 0.0 or args.calib_radius <= 0.0:
        ap.error("--radius and --calib-radius must be positive")
    if args.prior_std < 0.0 or args.calib_prior_std < 0.0:
        ap.error("prior standard deviations must be non-negative")

    # ── Select sites ─────────────────────────────────────────────
    sites = []
    if args.all_sites:
        sites = [f"{i:02d}" for i in range(1, 12)]
    else:
        site = args.site.zfill(2)
        if not site.isdecimal() or not (1 <= int(site) <= 11):
            print(f"WARNING: Site {args.site} out of range 01-11, using 01.")
            site = "01"
        sites = [site]

    # ── Output directory ─────────────────────────────────────────
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    summary_rows = []
    failure_reports = []

    DATA_ROOT = r"C:\Downloads\Programming\Datasets\UAV_VisLoc_dataset"

    # ── Process each site ────────────────────────────────────────
    for site_id in sites:
        print(f"\n{'='*60}")
        print(f"SITE {site_id}: Starting SAN demonstration")
        print(f"{'='*60}")

        site_start = time.time()

        # ── Load site ──────────────────────────────────────────────
        try:
            site = load_site(DATA_ROOT, site_id, args.map_gsd,
                             cache_dir=os.path.join(args.out, "cache"),
                             reference_map=args.reference_map)
        except (FileNotFoundError, NotImplementedError, ValueError) as e:
            print(f"  [FAIL] Site {site_id} could not be loaded: {e}. Skipping.")
            failure_reports.append(write_failure_report(args.out, site_id, "map loading", str(e)))
            continue

        # Select by the actual photo coordinates, not the old approximate site table.
        dem_path = args.dem
        dem_coverage = 1.0 if dem_path else 0.0
        if dem_path is None:
            photo_lat, photo_lon = site.frame.to_latlon(site.pos[:, 0], site.pos[:, 1])
            dem_path, dem_coverage = find_dem_tile_for_points(
                photo_lat, photo_lon, r"C:\Downloads\Programming\Datasets\DEM")
            if dem_path is None:
                print(f"WARNING: No DEM tile covers site {site_id}; "
                      "continuing without DEM (height = altitude above sea level).")
            else:
                print(f"  Auto-selected DEM: {os.path.basename(dem_path)} "
                      f"(covers {dem_coverage:.0%} of photo positions)")
        elif not os.path.isfile(dem_path):
            print(f"WARNING: Requested DEM does not exist: {dem_path}")

        # ── Attach DEM if available ───────────────────────────────
        if dem_path and os.path.exists(dem_path):
            try:
                dem = DEM.from_geotiff(dem_path, site.frame, res=30.0, extent_m=25000.0)
                attach_dem_fn(site, dem)
                raw_agl = site.height - site.ground
                site.agl_mode = choose_agl_mode(raw_agl)
                print(f"  DEM attached: terrain {site.ground.min():.0f}-{site.ground.max():.0f} m "
                      f"(std {site.ground.std():.1f} m); AGL {site.agl().min():.0f}-{site.agl().max():.0f} m "
                      f"(mode {site.agl_mode})")
            except ValueError as e:
                print(f"  DEM {os.path.basename(dem_path)} has no usable coverage for site "
                      f"{site_id} ({e}); using CSV altitude as-is.")
        else:
            print(f"  No DEM: using CSV altitude as-is (fine near sea level, "
                  f"wrong at high-altitude sites such as 05 Yunnan).")
        agl_mode_report = site.agl_mode if site.ground is not None else "csv-altitude"

        # ── Calibration ────────────────────────────────────────────
        map_col, map_row = site.ref.enu_to_pix(site.pos[:, 0], site.pos[:, 1])
        map_covered = ((map_col >= 0) & (map_col < site.ref.image.shape[1]) &
                       (map_row >= 0) & (map_row < site.ref.image.shape[0]))
        n_outside_map = int((~map_covered).sum())
        if n_outside_map:
            print(f"  WARNING: {n_outside_map}/{len(site)} photo centres lie outside the satellite map; "
                  "they will be excluded from calibration/evaluation.")
        if args.reference_map:
            print(f"  Using custom satellite reference: {', '.join(os.path.basename(p) for p in args.reference_map)}")
        narrow_extent_m = min(site.ref.image.shape) * site.ref.gsd
        if narrow_extent_m < 2.0 * max(args.radius, args.calib_radius):
            print(f"  WARNING: reference map's narrow dimension is only {narrow_extent_m:.0f} m; "
                  "the configured search radius exceeds available map coverage. "
                  "Use a tighter prior/radius or a wider satellite reference.")

        try:
            calib_idx, eval_idx = calibration_eval_split(
                site, args.n_calib, args.n_eval, allow_overlap=args.allow_overlap)
        except ValueError as e:
            print(f"  [FAIL] Cannot create calibration/evaluation split: {e}. Skipping site {site_id}.")
            failure_reports.append(write_failure_report(args.out, site_id, "data split", str(e)))
            continue
        if len(calib_idx) != args.n_calib or len(eval_idx) != args.n_eval:
            print(f"  [INFO] Site has {len(site)} photos; using {len(calib_idx)} calibration and "
                  f"{len(eval_idx)} evaluation photos.")
        if args.allow_overlap:
            print("  [WARNING] Calibration/evaluation overlap is enabled; metrics are exploratory only.")

        split_label = "selected" if args.allow_overlap else "held-out"
        eval_label = "evaluation" if args.allow_overlap else "held-out evaluation"
        print(f"  Calibrating photo GSD and yaw convention on {len(calib_idx)} {split_label} photos ...")
        site_matcher = args.matcher
        matcher = make_matcher(site_matcher, keypoints=args.keypoints, device=args.device)

        try:
            cal = calibrate(
                site, matcher=matcher, n_frames=len(calib_idx),
                k_grid=DEFAULT_K_GRID,
                rotation_steps=24,
                hypotheses="grid",
                accept_m=args.calib_accept_m,
                prior_std=args.calib_prior_std,
                radius=args.calib_radius,
                reduce=args.calib_reduce,
                frame_indices=calib_idx,
                min_matched=3,
                tilt=not args.no_tilt,
                verbose=True,
            )
        except RuntimeError as e:
            print(f"  [FAIL] Calibration failed: {e}")
            print(f"    Retrying with --matcher sift and --reduce 2 ...")
            try:
                cal = calibrate(
                    site, matcher=OpenCVMatcher(n_features=args.keypoints), n_frames=len(calib_idx),
                    k_grid=DEFAULT_K_GRID,
                    rotation_steps=12,
                    hypotheses="grid",
                    accept_m=args.calib_accept_m,
                    prior_std=args.calib_prior_std,
                    radius=args.calib_radius,
                    min_matched=3,
                    tilt=not args.no_tilt,
                    reduce=2,
                    frame_indices=calib_idx,
                    verbose=True,
                )
                print(f"  [OK] Calibration succeeded with SIFT + reduce=2.")
                site_matcher = "sift"
            except RuntimeError as fallback_error:
                print(f"  [FAIL] Calibration failed even with SIFT. Skipping site {site_id}.")
                failure_reports.append(write_failure_report(
                    args.out, site_id, "calibration", f"LightGlue: {e}; SIFT fallback: {fallback_error}"))
                continue

        print(f"  [OK] Calibration: yaw = {cal.sign:+d} x {cal.yaw_source} + "
              f"{cal.offset_deg:.1f} deg (spread {cal.spread_deg:.1f} deg), "
              f"GSD = {cal.k_gsd:.3e} x height ({cal.n_used} photos used)")
        eval_heading_count = max(args.headings, 24 if cal.spread_deg > 20.0 else args.headings)
        if eval_heading_count > args.headings:
            print(f"  WARNING: yaw calibration spread is {cal.spread_deg:.1f} deg; "
                  f"expanding initial search to {eval_heading_count} headings.")
        print(f"  -> Map-vs-recorded-GPS offset: {cal.describe_offset()}")

        # ── Evaluation with adaptive retry ────────────────────────
        print(f"  Localising {len(eval_idx)} {eval_label} photos from a ~{args.prior_std:.0f} m wrong prior ...")

        matcher_name = "sift" if site_matcher == "sift" else "lightglue"
        base_headings = [int(i) for i in eval_idx]

        records, s, retry_count = evaluate_with_retry(
            site=site, cal=cal, matcher_name=matcher_name, device=args.device,
            n_frames=len(eval_idx),
            reduce=args.reduce,
            prior_std=args.prior_std,
            radius=args.radius,
            max_scale_dev=args.max_scale_dev,
            max_rot_deg=args.max_rot_deg,
            min_success_rate=args.min_success_rate,
            max_retries=args.max_retries,
            base_headings=base_headings,
            min_inlier_ratio=args.min_inlier_ratio,
            min_spatial_coverage=args.min_spatial_coverage,
            prior_innovation_sigma=args.prior_innovation_sigma,
            temporal_max_speed=args.temporal_max_speed,
            temporal_slack=args.temporal_slack,
            initial_heading_count=eval_heading_count,
            ambiguity_margin=args.ambiguity_margin,
            ambiguity_distance_m=args.ambiguity_distance,
            keypoints=args.keypoints,
        )

        # ── Summarise ──────────────────────────────────────────────
        tilt = None
        try:
            from gdnav.visloc_eval import tilt_analysis
            tilt = tilt_analysis(site, records)
        except Exception:
            pass

        tilt_str = ""
        if tilt:
            corr_items = [f"{k}: r={v[0]:+.2f}" for k, v in tilt.items() if '~' in k]
            if corr_items:
                tilt_str = f"camera-tilt correlation: {'; '.join(corr_items)}; "

        keypoints_used = max((int(r.get("keypoints", args.keypoints)) for r in records),
                            default=args.keypoints)

        # ── Markdown report ────────────────────────────────────────
        md_lines = [
            f"# SAN on real UAV-VisLoc photos - site {site_id}",
            "",
            f"- map coverage: {int(map_covered.sum())}/{len(site)} photo centres inside reference; "
            f"DEM: {os.path.basename(dem_path) if dem_path else 'none'}; AGL mode: {agl_mode_report}",
            f"- {eval_label.capitalize()} photos: {s['photos']}; candidate solutions after match/prior gates: "
            f"{s['candidate_fixes']}; ambiguous: {s['ambiguous_fixes']}; "
            f"temporal rejections: {s['temporal_rejections']}; "
            f"trusted locks after temporal gate: {s['fixes']} ({100 * s['success_rate']:.0f}%)",
            f"- start-position error (the prior): median {s['median_prior_err_m']:.0f} m",
            f"- constant map-vs-recorded-GPS offset removed: {cal.describe_offset()}",
            f"- camera-tilt correction: {'ON' if cal.tilt else 'off'}",
            f"- fix error vs recorded GPS after corrections: median {s['median_err_m']:.1f} m, "
            f"90th percentile {s['p90_err_m']:.1f} m, max {s['max_err_m']:.1f} m "
            f"(no corrections at all: median {s['median_raw_err_m']:.1f} m)",
            f"- trusted fixes over 60 m: {s['wrong_fixes']}; pre-temporal candidate locks over 60 m: "
            f"{s['candidate_wrong_fixes']}",
            f"- calibration: yaw = {cal.sign:+d} x {cal.yaw_source} + {cal.offset_deg:.1f} deg; "
            f"GSD = {cal.k_gsd:.3e} x height; map gsd {args.map_gsd} m/px; "
            f"calibration photos decoded at 1/{args.calib_reduce}, evaluation photos at 1/{args.reduce}; "
            f"matcher {site_matcher} ({keypoints_used} keypoints used)",
            f"- adaptive retries: {retry_count} (min success rate {100*args.min_success_rate:.0f}%)",
            f"- initial heading hypotheses: {eval_heading_count}",
            f"- lock gates: inlier ratio >= {args.min_inlier_ratio:.3f}; spatial coverage >= "
            f"{args.min_spatial_coverage:.3f}; prior innovation <= {args.prior_innovation_sigma:.1f} sigma; "
            f"temporal speed <= {args.temporal_max_speed:.1f} m/s + {args.temporal_slack:.0f} m",
        ]
        if tilt_str:
            md_lines.append(f"- {tilt_str}")

        md_lines.extend([
            "",
            "Note: the recorded GPS is itself only metre-level accurate, so errors of a few metres "
            "are at the noise floor.",
        ])

        md_path = os.path.join(args.out, f"visloc_site{site_id}_san.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"  [OK] Wrote {md_path}")

        csv_path = os.path.join(args.out, f"visloc_site{site_id}_san.csv")
        csv_fields = ["photo_index", "time_s", "keypoints", "candidate_lock", "trusted_lock", "error_m",
                      "prior_error_m", "prior_innovation_m", "inliers", "inlier_ratio",
                      "inlier_coverage", "median_reproj_px", "sigma_m", "scale", "rotation_deg",
                      "prior_rejections", "ambiguity", "ambiguity_candidates",
                      "temporal_rejected", "temporal_jump_m", "reason"]
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in records:
                writer.writerow({
                    "photo_index": r["i"], "time_s": r.get("time_s"),
                    "keypoints": r.get("keypoints", args.keypoints),
                    "candidate_lock": int(bool(r.get("raw_ok"))), "trusted_lock": int(bool(r["ok"])),
                    "error_m": r.get("err"), "prior_error_m": r.get("prior_err"),
                    "prior_innovation_m": r.get("innovation_m"), "inliers": r.get("inliers"),
                    "inlier_ratio": r.get("inlier_ratio"), "inlier_coverage": r.get("inlier_coverage"),
                    "median_reproj_px": r.get("median_reproj_px"), "sigma_m": r.get("sigma"),
                    "scale": r.get("scale"),
                    "rotation_deg": r.get("rot"),
                    "prior_rejections": r.get("prior_rejections", 0),
                    "ambiguity": int(bool(r.get("ambiguous"))),
                    "ambiguity_candidates": r.get("ambiguity_candidates", 0),
                    "temporal_rejected": int(bool(r.get("temporal_rejected"))),
                    "temporal_jump_m": r.get("temporal_jump_m"), "reason": r.get("reason", ""),
                })
        print(f"  [OK] Wrote per-photo diagnostics {csv_path}")

        run_path = os.path.join(args.out, f"visloc_site{site_id}_san_run.json")
        run_info = {
            "site": site_id,
            "photo_count": len(site),
            "map_covered_photos": int(map_covered.sum()),
            "dem_path": dem_path,
            "reference_maps": args.reference_map,
            "agl_mode": agl_mode_report,
            "matcher": site_matcher,
            "keypoints": args.keypoints,
            "keypoints_used": keypoints_used,
            "map_gsd_m_per_px": args.map_gsd,
            "calibration_indices": [int(i) for i in calib_idx],
            "evaluation_indices": [int(i) for i in eval_idx],
            "calibration_seed": 0,
            "evaluation_prior_seed": 1,
            "calibration_reduce": args.calib_reduce,
            "evaluation_reduce": args.reduce,
            "initial_heading_count": eval_heading_count,
            "adaptive_retries": retry_count,
            "calibration_prior_std_m": args.calib_prior_std,
            "calibration_radius_m": args.calib_radius,
            "evaluation_prior_std_m": args.prior_std,
            "evaluation_radius_m": args.radius,
            "integrity_gates": {
                "min_inlier_ratio": args.min_inlier_ratio,
                "min_spatial_coverage": args.min_spatial_coverage,
                "ambiguity_margin": args.ambiguity_margin,
                "ambiguity_distance_m": args.ambiguity_distance,
                "prior_innovation_sigma": args.prior_innovation_sigma,
                "temporal_max_speed_mps": args.temporal_max_speed,
                "temporal_slack_m": args.temporal_slack,
            },
            "calibration": dataclasses.asdict(cal),
            "summary": s,
        }
        with open(run_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(run_info), f, indent=2, allow_nan=False)
        print(f"  [OK] Wrote reproducible run metadata {run_path}")

        # ── PNG plot ───────────────────────────────────────────────
        fig, ax = plt.subplots(1, 2, figsize=(13, 6))
        ref = site.ref
        w, h = ref.image.shape
        ext = [ref.e0 - ref.gsd / 2, ref.e0 + (w - 0.5) * ref.gsd,
               ref.n0 - (h - 0.5) * ref.gsd, ref.n0 + ref.gsd / 2]
        step = max(1, max(h, w) // 1500)

        ax[0].imshow(ref.image[::step, ::step], cmap="gray", extent=ext)
        ax[0].plot(*site.pos.T, ".", color="yellow", ms=2, label="all photos")
        good = [r for r in records if r["ok"]]
        bad = [r for r in records if not r["ok"]]
        if good:
            p = np.array([r["true"] for r in good])
            sc = ax[0].scatter(p[:, 0], p[:, 1], c=[min(r["err"], 30) for r in good],
                               cmap="RdYlGn_r", s=28, vmin=0, vmax=30,
                               edgecolors="k", linewidths=0.4,
                               label="fix (colour = error, capped at 30 m)")
            fig.colorbar(sc, ax=ax[0], shrink=0.6, label="error [m]")
        if bad:
            p = np.array([r["true"] for r in bad])
            ax[0].plot(p[:, 0], p[:, 1], "rx", ms=7, label="no fix")
        ax[0].set_title(f"Site {site_id}: {s['fixes']}/{s['photos']} photos localised")
        ax[0].legend(fontsize=7, loc="upper right")
        ax[0].set_xlabel("east [m]"); ax[0].set_ylabel("north [m]")

        if good:
            errs = np.array([r["err"] for r in good])
            ax[1].hist(np.clip(errs, 0, 60), bins=30, color="tab:green")
            ax[1].axvline(np.median(errs), color="k", ls="--",
                          label=f"median {np.median(errs):.1f} m")
            ax[1].set_xlabel("fix error vs recorded GPS [m] (clipped at 60)")
            ax[1].set_ylabel("photos")
            ax[1].legend()
        ax[1].set_title("Error distribution")
        ax[1].grid(True, which="both", alpha=0.3)

        fig.tight_layout()
        png_path = os.path.join(args.out, f"visloc_site{site_id}_san.png")
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        print(f"  [OK] Wrote {png_path}")

        # ── Summary row ────────────────────────────────────────────
        reasons = []
        for r in records:
            if not r["ok"]:
                reasons.append(r["reason"].split(" (")[0])
        reasons_str = "; ".join(f"{k}: {v}" for k, v in
                                {r: reasons.count(r) for r in set(reasons)}.items()
                                ) if reasons else "none"

        row = {
            "site": site_id,
            "photos": s["photos"],
            "fixes": s["fixes"],
            "rate_pct": 100 * s["success_rate"],
            "median_err_m": s["median_err_m"],
            "p90_err_m": s["p90_err_m"],
            "max_err_m": s["max_err_m"],
            "wrong_fixes": s["wrong_fixes"],
            "reasons": reasons_str,
            "cal_yaw": f"{cal.sign:+d} x {cal.yaw_source} + {cal.offset_deg:.1f} deg",
            "cal_spread": f"{cal.spread_deg:.1f} deg",
            "cal_offset": f"{cal.offset_en[0]:+.1f}, {cal.offset_en[1]:+.1f} m",
            "matcher": site_matcher,
            "demo_time_mins": (time.time() - site_start) / 60,
            "retries": retry_count,
        }
        summary_rows.append(row)

        print(f"  [OK] Site {site_id} complete: {s['fixes']}/{s['photos']} "
              f"({100*s['success_rate']:.0f}%) median error {s['median_err_m']:.1f} m "
              f"(candidates: {s['candidate_fixes']}, ambiguity rejects: {s['ambiguous_fixes']}, "
              f"temporal rejects: {s['temporal_rejections']}, "
              f"retries: {retry_count})")

    # ── Grand summary ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("GRAND SUMMARY ACROSS SITES")
    print(f"{'='*60}")
    print(f"{'site':>4} {'photos':>6} {'fixes':>6} {'rate%':>5} {'median':>6} "
          f"{'p90':>5} {'max':>4} {'wrong':>5} {'retries':>7} {'reasons':>18} {'yaw':>16} {'matcher':>10}")
    for row in summary_rows:
        print(f"{row['site']:>4} {row['photos']:>6} {row['fixes']:>6} "
              f"{row['rate_pct']:>5.1f} {row['median_err_m']:>6.1f} "
              f"{row['p90_err_m']:>5.1f} {row['max_err_m']:>4.1f} "
              f"{row['wrong_fixes']:>5} {row['retries']:>7} "
              f"{row['reasons'][:18]:>18} {row['cal_yaw'][:16]:>16} {row['matcher']:>10}")

    print(f"\nAll results written to: {args.out}/")
    print("Key files per site:")
    print("  - visloc_siteXX_san.md   (Markdown report)")
    print("  - visloc_siteXX_san.png  (error distribution + map plot)")
    print("  - visloc_siteXX_san.csv  (per-photo lock diagnostics)")
    print("  - cache/                 (resampled satellite map)")
    if failure_reports:
        print("Sites with explicit failure reports:")
        for path in failure_reports:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
