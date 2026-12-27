#!/usr/bin/env python3
"""
INS + Scene Aided Navigation (SAN) Fusion Demo.

Compares INS-only dead reckoning vs INS+SAN fusion on real UAV-VisLoc flights.
Shows how SAN position fixes bound INS drift when GPS is unavailable.

Usage:
    # Single site comparison (INS only vs INS+SAN)
    python scripts/demo_san_fusion.py --site 03 --matcher lightglue --device cuda --out results

    # All sites with results table
    python scripts/demo_san_fusion.py --all-sites --matcher lightglue --device cuda --out results

    # With DEM for accurate height-above-ground
    python scripts/demo_san_fusion.py --site 03 --matcher lightglue --device cuda \
        --dem "C:/Downloads/Programming/Datasets/DEM/Copernicus_DSM_COG_10_N30_00_E120_00_DEM.tif" \
        --out results

Dataset root: C:/Downloads/Programming/Datasets/UAV_VisLoc_dataset
DEM directory: C:/Downloads/Programming/Datasets/DEM
"""

from __future__ import annotations

import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.dem import DEM, find_dem_tile_for_points
from gdnav.realrun import RealFusionConfig, build_real_run, flight_segments, run_real_fusion
from gdnav.visloc import attach_dem, choose_agl_mode, load_site
from gdnav.visloc_eval import calibrate, calibration_from_json, calibration_to_json, make_matcher
from gdnav.pipeline import summarise


DATA_ROOT = r"C:\Downloads\Programming\Datasets\UAV_VisLoc_dataset"
DEM_DIR = r"C:\Downloads\Programming\Datasets\DEM"

def run_site(site_id: str, matcher, device: str | None, out: str,
             n_calib: int = 40, n_eval_photos: int | None = None,
             bias_mg: float = 1.0, seeds: int = 1,
             san_every: int = 1, prior_std: float = 5.0,
             max_photos: int = 200, dem_path: str | None = None):
    """Run INS-only vs INS+SAN fusion on one site."""
    print(f"\n{'='*70}")
    print(f"INS + SAN Fusion - Site {site_id}")
    print(f"{'='*70}")

    site_start = time.time()

    # ── Load site ──────────────────────────────────────────────
    site = load_site(DATA_ROOT, site_id, 0.5, cache_dir=os.path.join(out, "cache"))

    # ── Attach DEM ─────────────────────────────────────────────
    if dem_path is None:
        photo_lat, photo_lon = site.frame.to_latlon(site.pos[:, 0], site.pos[:, 1])
        dem_path, coverage = find_dem_tile_for_points(photo_lat, photo_lon, DEM_DIR)
        if dem_path:
            print(f"  Auto-selected DEM: {os.path.basename(dem_path)} "
                  f"(covers {coverage:.0%} of photo positions)")
    if dem_path and os.path.exists(dem_path):
        try:
            dem = DEM.from_geotiff(dem_path, site.frame, res=30.0, extent_m=25000.0)
            attach_dem(site, dem)
            site.agl_mode = choose_agl_mode(site.height - site.ground)
            print(f"  DEM: {os.path.basename(dem_path)}, terrain {site.ground.min():.0f}-{site.ground.max():.0f} m, "
                  f"AGL mode {site.agl_mode}")
        except ValueError as exc:
            print(f"  DEM {os.path.basename(dem_path)} has no usable coverage for site "
                  f"{site_id} ({exc}); using CSV altitude.")
    else:
        print(f"  No DEM; using CSV altitude.")

    # ── Calibrate ──────────────────────────────────────────────
    cal_path = os.path.join(out, f"calib_site{site_id}.json")
    if os.path.exists(cal_path):
        print(f"  Reusing calibration from {cal_path}")
        cal = calibration_from_json(cal_path)
        if site.agl_mode != cal.agl_mode:
            site.agl_mode = cal.agl_mode
    else:
        print(f"  Calibrating (photo GSD, yaw convention, GPS offset) ...")
        from gdnav.visloc_eval import DEFAULT_K_GRID
        k_grid = DEFAULT_K_GRID
        cal = calibrate(site, matcher=matcher, n_frames=n_calib, k_grid=k_grid,
                        rotation_steps=12, hypotheses="grid", verbose=True)
        calibration_to_json(cal, cal_path)
    print(f"  GSD={cal.k_gsd:.3e} x height, yaw={cal.yaw_source} offset={cal.offset_deg:.1f} deg, "
          f"n_used={cal.n_used}")

    # ── Build real run ─────────────────────────────────────────
    rr = build_real_run(site, cal, seed=0, bias_std=bias_mg * 9.81e-3,
                        max_photos=max_photos)

    # ── Run INS only (A) ───────────────────────────────────────
    cfg = RealFusionConfig(san_every=san_every, init_pos_std=prior_std)
    res_ins = run_real_fusion(rr, use_tan=False, use_san=False, cfg=cfg,
                              matcher=matcher, seed=0, label="INS only")
    s_ins = summarise(res_ins, skip=int(60 / rr.truth.dt), wrong_fix_m=60.0)

    # ── Run INS + SAN (C) ──────────────────────────────────────
    res_san = run_real_fusion(rr, use_tan=False, use_san=True, cfg=cfg,
                              matcher=matcher, seed=0, label="INS + SAN")
    s_san = summarise(res_san, skip=int(60 / rr.truth.dt), wrong_fix_m=60.0)

    # ── Print comparison ───────────────────────────────────────
    print(f"\n  {'Config':<15} {'RMSE':>8} {'CEP50':>8} {'CEP95':>8} {'Max':>8} "
          f"{'SAN tries':>9} {'SAN acc':>8} {'SAN med':>8}")
    print(f"  {'-' * 70}")
    print(f"  {'INS only':<15} {s_ins['rmse_m']:>8.1f} {s_ins['cep50_m']:>8.1f} "
          f"{s_ins['cep95_m']:>8.1f} {s_ins['max_m']:>8.1f} {'-':>9} {'-':>8} {'-':>8}")
    print(f"  {'INS + SAN':<15} {s_san['rmse_m']:>8.1f} {s_san['cep50_m']:>8.1f} "
          f"{s_san['cep95_m']:>8.1f} {s_san['max_m']:>8.1f} "
          f"{s_san['SAN_tried']:>9} {s_san['SAN_accepted']:>8} {s_san['SAN_med_err']:>8.1f}")

    improvement = (s_ins['cep50_m'] - s_san['cep50_m']) / s_ins['cep50_m'] * 100
    print(f"\n  SAN reduces CEP50 error by {improvement:.0f}% "
          f"({s_ins['cep50_m']:.1f} m -> {s_san['cep50_m']:.1f} m)")

    # ── Plot ───────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))

    # Plot 1: Trajectory on map
    ref = site.ref
    w, h = ref.image.shape
    ext = [ref.e0 - ref.gsd / 2, ref.e0 + (w - 0.5) * ref.gsd,
           ref.n0 - (h - 0.5) * ref.gsd, ref.n0 + ref.gsd / 2]
    step = max(1, max(h, w) // 1500)
    ax[0].imshow(ref.image[::step, ::step], cmap="gray", extent=ext)
    ax[0].plot(*res_ins.truth_p.T, "g-", lw=2, label="truth", alpha=0.7)
    ax[0].plot(*res_ins.est_p.T, "r--", lw=1.5, label="INS only")
    ax[0].plot(*res_san.est_p.T, "c-", lw=1.5, label="INS + SAN")
    ax[0].set_xlim(res_ins.truth_p[:, 0].min() - 500, res_ins.truth_p[:, 0].max() + 500)
    ax[0].set_ylim(res_ins.truth_p[:, 1].min() - 500, res_ins.truth_p[:, 1].max() + 500)
    ax[0].legend(fontsize=7, loc="upper right")
    ax[0].set_title(f"Site {site_id}: Trajectory on satellite map")
    ax[0].set_xlabel("east [m]"); ax[0].set_ylabel("north [m]")

    # Plot 2: Error vs time
    t = rr.truth.t
    err_ins = np.hypot(*(res_ins.est_p - res_ins.truth_p).T)
    err_san = np.hypot(*(res_san.est_p - res_san.truth_p).T)
    ax[1].plot(t, err_ins, "r--", lw=1.5, label="INS only")
    ax[1].plot(t, err_san, "c-", lw=1.5, label="INS + SAN")
    ax[1].axhline(60, color="k", ls=":", alpha=0.5, label="60 m threshold")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position error [m]")
    ax[0].set_title(f"Site {site_id}: Position error vs time")
    ax[1].legend(fontsize=7)
    ax[1].grid(True, alpha=0.3)
    ax[1].set_yscale("log")

    fig.tight_layout()
    png_path = os.path.join(out, f"fusion_site{site_id}.png")
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    print(f"  [OK] Wrote {png_path}")

    # ── Markdown report ────────────────────────────────────────
    md = [
        f"# INS + SAN Fusion - site {site_id}",
        "",
        f"- matcher: {matcher.__class__.__name__}, device: {device or 'auto'}",
        f"- photos in segment: {len(rr.photo_idx)}, duration: {rr.truth.t[-1]/60:.1f} min",
        f"- path length: {float(np.sum(np.hypot(*np.diff(rr.truth.p, axis=0).T)))/1000:.1f} km",
        "",
        "| Config | RMSE [m] | CEP50 [m] | CEP95 [m] | Max [m] | SAN tries | SAN accepted | SAN med err |",
        "|---|---|---|---|---|---|---|---|",
        f"| INS only | {s_ins['rmse_m']:.1f} | {s_ins['cep50_m']:.1f} | {s_ins['cep95_m']:.1f} | {s_ins['max_m']:.1f} | - | - | - |",
        f"| INS + SAN | {s_san['rmse_m']:.1f} | {s_san['cep50_m']:.1f} | {s_san['cep95_m']:.1f} | {s_san['max_m']:.1f} | "
        f"{s_san['SAN_tried']} | {s_san['SAN_accepted']} | {s_san['SAN_med_err']:.1f} |",
        "",
        f"- SAN reduces CEP50 error by {improvement:.0f}%",
        f"- SAN wrong fixes: {s_san['SAN_wrong']}",
    ]
    md_path = os.path.join(out, f"fusion_site{site_id}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"  [OK] Wrote {md_path}")
    print(f"  Site {site_id} complete in {time.time()-site_start:.0f}s")

    return {"site": site_id, "ins": s_ins, "san": s_san, "improvement": improvement}


def main():
    ap = argparse.ArgumentParser(
        description="INS + SAN Fusion Demo on UAV-VisLoc flights",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--site", type=str, default="03", help="Site ID (01-11). Default 03.")
    ap.add_argument("--all-sites", action="store_true", help="Run on all 11 sites.")
    ap.add_argument("--matcher", type=str, default="lightglue", choices=["sift", "lightglue"],
                    help="Matcher: lightglue (default, robust) or sift (CPU baseline).")
    ap.add_argument("--device", type=str, default=None, help="LightGlue device (auto-detect CUDA).")
    ap.add_argument("--map-gsd", type=float, default=0.5, help="Satellite map GSD [m/px].")
    ap.add_argument("--dem", type=str, default=None, help="DEM tile path (auto-selected if not given).")
    ap.add_argument("--out", type=str, default="results", help="Output directory.")
    ap.add_argument("--n-calib", type=int, default=40, help="Photos for calibration.")
    ap.add_argument("--bias-mg", type=float, default=1.0, help="IMU accelerometer bias [milli-g].")
    ap.add_argument("--seeds", type=int, default=1, help="IMU bias seeds.")
    ap.add_argument("--san-every", type=int, default=1, help="Use every n-th photo for SAN.")
    ap.add_argument("--prior-std", type=float, default=5.0, help="Initial position std [m].")
    ap.add_argument("--max-photos", type=int, default=200, help="Max photos per segment for fusion (speed).")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    matcher = make_matcher(args.matcher, keypoints=4096, device=args.device)

    sites = [f"{i:02d}" for i in range(1, 12)] if args.all_sites else [args.site.zfill(2)]
    results = []

    for site_id in sites:
        try:
            r = run_site(site_id, matcher, args.device, args.out,
                         n_calib=args.n_calib, bias_mg=args.bias_mg, seeds=args.seeds,
                         san_every=args.san_every, prior_std=args.prior_std,
                         max_photos=args.max_photos, dem_path=args.dem)
            results.append(r)
        except Exception as e:
            print(f"  [FAIL] Site {site_id}: {e}")

    # ── Grand summary ──────────────────────────────────────────
    print(f"\n{'='*70}")
    print("INS + SAN FUSION - GRAND SUMMARY")
    print(f"{'='*70}")
    print(f"{'site':>4} {'INS RMSE':>9} {'SAN RMSE':>9} {'INS CEP50':>9} {'SAN CEP50':>9} "
          f"{'Improv.':>8} {'SAN rate':>8}")
    print(f"{'-' * 70}")
    for r in results:
        ins = r["ins"]; san = r["san"]
        impr = (ins["cep50_m"] - san["cep50_m"]) / ins["cep50_m"] * 100
        san_rate = san["SAN_accepted"] / max(1, san["SAN_tried"]) * 100
        print(f"{r['site']:>4} {ins['rmse_m']:>9.1f} {san['rmse_m']:>9.1f} "
              f"{ins['cep50_m']:>9.1f} {san['cep50_m']:>9.1f} {impr:>7.0f}% {san_rate:>7.1f}%")


if __name__ == "__main__":
    main()
