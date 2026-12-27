"""SAN test results across all UAV-VisLoc scenes (site by site, and by how textured each photo is).

    python scripts/eval_all_sites.py --root "C:\\...\\UAV_VisLoc_dataset" --dem-dir "C:\\...\\DEM" --matcher lightglue

For each site: load, (auto-)calibrate, localise ~150 evenly spaced photos from a start position ~50 m off, and record
success rate, error and a per-photo texture score. Site 07 (30 photos, no yaw) is omitted by default; adjacent tiles
such as Site 09 are mosaicked by the loader. Re-runs reuse results/calib_site<NN>.json; a site where calibration fails
is reported as 'SAN not usable'.
Writes results/all_sites_san.md, results/all_sites_san.csv (per photo) and results/all_sites_san.png.
"""
import argparse
import csv
import glob
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.dem import DEM, find_dem_tile_for_points
from gdnav.visloc import attach_dem, choose_agl_mode, load_site, read_drone_gray
from gdnav.visloc_eval import (calibrate, calibration_from_json, calibration_to_json, evaluate_san, make_matcher,
                               summarise_records, texture_score, textured_idx, _spread_idx)


def region_names(root):
    names = {}
    for p in glob.glob(os.path.join(root, "*coordinates_range*")):
        for ln in open(p, encoding="utf-8-sig", errors="replace").read().splitlines()[1:]:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 6 and parts[0].lower().startswith("satellite"):
                names.setdefault(parts[0][9:11], parts[5])
    return names


def calibration_eval_split(site, n_calib: int, n_eval: int):
    col, row = site.ref.enu_to_pix(site.pos[:, 0], site.pos[:, 1])
    eligible = np.flatnonzero((col >= 0) & (col < site.ref.image.shape[1]) &
                              (row >= 0) & (row < site.ref.image.shape[0]))
    n = len(eligible)
    if n < 4:
        raise ValueError(f"only {n} photo centres lie inside the reference map")
    if n_eval >= n:
        calib_count = min(max(3, int(n_calib)), max(3, n // 2), n - 1)
        eval_count = n - calib_count
    elif n_calib + n_eval > n:
        calib_count = min(max(3, int(n_calib)), max(3, n // 2), n - 1)
        eval_count = n - calib_count
    else:
        eval_count = max(1, int(n_eval))
        calib_count = min(max(3, int(n_calib)), n - eval_count)
    eval_idx = eligible[_spread_idx(n, eval_count)]
    calib_pool = np.setdiff1d(eligible, eval_idx, assume_unique=True)
    calib_idx = textured_idx(site, min(calib_count, len(calib_pool)), candidates=calib_pool)
    return calib_idx, eval_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sites", nargs="+", default=["01", "02", "03", "04", "05", "06", "08", "09", "10", "11"])
    ap.add_argument("--dem-dir", default=None, help="folder with Copernicus tiles (fetch_dem.py); optional")
    ap.add_argument("--matcher", default="lightglue", choices=["sift", "lightglue"])
    ap.add_argument("--keypoints", type=int, default=4096)
    ap.add_argument("--map-gsd", type=float, default=0.5)
    ap.add_argument("--n-calib", type=int, default=40)
    ap.add_argument("--calib-reduce", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--photo-reduce", type=int, default=1, choices=[1, 2, 4, 8])
    ap.add_argument("--prior-std", type=float, default=50.0)
    ap.add_argument("--radius", type=float, default=150.0)
    ap.add_argument("--min-photos", type=int, default=100)
    ap.add_argument("--k-min", type=float, default=1.8e-4)
    ap.add_argument("--k-max", type=float, default=3.5e-4)
    ap.add_argument("--k-steps", type=int, default=3)
    ap.add_argument("--photo-downscale", type=float, default=1.0,
                    help="shrink photos by this factor before matching (the sensor study found 3-4 helps; try 3)")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    matcher = make_matcher(args.matcher, args.keypoints)
    names = region_names(args.root)
    k_grid = tuple(float(x) for x in np.geomspace(args.k_min, args.k_max, args.k_steps))

    site_rows, photo_rows = [], []
    for sid in args.sites:
        ts = time.time()
        print(f"\n=== site {sid} {names.get(sid, '')} ===")
        row = dict(site=sid, region=names.get(sid, ""), status="")
        try:
            site = load_site(args.root, sid, args.map_gsd, cache_dir=args.cache_dir)
        except (NotImplementedError, FileNotFoundError, ValueError) as e:
            row["status"] = f"skipped: {e}"
            site_rows.append(row); print("  ", row["status"]); continue
        if len(site) < args.min_photos:
            row["status"] = f"skipped: only {len(site)} photos"
            site_rows.append(row); print("  ", row["status"]); continue
        row["photos"] = len(site)
        if args.dem_dir:
            photo_lat, photo_lon = site.frame.to_latlon(site.pos[:, 0], site.pos[:, 1])
            tile, coverage = find_dem_tile_for_points(photo_lat, photo_lon, args.dem_dir)
            if tile:
                try:
                    attach_dem(site, DEM.from_geotiff(tile, site.frame, res=30.0, extent_m=25000.0))
                    raw = site.height - site.ground
                    site.agl_mode = choose_agl_mode(raw)
                    row["terrain_std_m"] = float(site.ground.std())
                    print(f"  DEM attached: {os.path.basename(tile)} ({coverage:.0%} photo coverage, "
                          f"terrain std {site.ground.std():.1f} m, height-above-ground mode '{site.agl_mode}')")
                except ValueError as e:
                    print(f"  DEM {os.path.basename(tile)} has no usable coverage ({e}); using raw height")
            else:
                print("  no DEM tile covers this site's photo coordinates; using raw height")
        try:
            calib_idx, eval_idx = calibration_eval_split(site, args.n_calib, args.n_eval)
        except ValueError as e:
            row["status"] = f"skipped: {e}"
            site_rows.append(row); print("  ", row["status"]); continue
        if len(calib_idx) != args.n_calib or len(eval_idx) != args.n_eval:
            print(f"  using {len(calib_idx)} calibration and {len(eval_idx)} held-out photos")

        cal_path = os.path.join(args.out,
                                f"calib_site{sid}_heldout_{args.matcher}_c{args.n_calib}_e{args.n_eval}_"
                                f"cr{args.calib_reduce}_gsd{args.map_gsd}_{site.agl_mode}.json")
        try:
            if os.path.exists(cal_path) and not args.recalibrate:
                cal = calibration_from_json(cal_path)
                if args.dem_dir and site.ground is not None and cal.agl_mode != site.agl_mode:
                    print(f"  note: calibration was made with height-above-ground mode '{cal.agl_mode}'; using that")
                    site.agl_mode = cal.agl_mode
            else:
                cal = calibrate(site, matcher=matcher, n_frames=len(calib_idx), k_grid=k_grid, verbose=False,
                                hypotheses="csv" if args.matcher == "lightglue" else "grid",
                                reduce=args.calib_reduce, frame_indices=calib_idx)
                calibration_to_json(cal, cal_path)
        except RuntimeError as e:
            row["status"] = "SAN not usable here (calibration failed: too few photos matched)"
            site_rows.append(row); print("  ", row["status"]); continue
        recs = evaluate_san(site, cal, matcher=matcher, n_frames=len(eval_idx), prior_std=args.prior_std,
                            radius=args.radius, verbose=False, reduce=args.photo_reduce,
                            photo_downscale=args.photo_downscale, frame_indices=eval_idx)
        s = summarise_records(recs)
        tex = [texture_score(read_drone_gray(site.paths[r["i"]], 8)) for r in recs]
        for r, t_ in zip(recs, tex):
            photo_rows.append(dict(site=sid, photo=r["i"], ok=int(r["ok"]), err=r.get("err", float("nan")),
                                   inliers=r.get("inliers", 0), texture=t_, reason="" if r["ok"] else r["reason"]))
        row.update(status="ok", success=s["success_rate"], median_err=s["median_err_m"], p90_err=s["p90_err_m"],
                   max_err=s["max_err_m"], wrong=s["wrong_fixes"], k_gsd=cal.k_gsd, offset=cal.describe_offset(),
                   texture_med=float(np.median(tex)), n_eval=len(recs))
        site_rows.append(row)
        print(f"  localised {100 * s['success_rate']:.0f}% of {len(recs)}; median error {s['median_err_m']:.1f} m, "
              f"p90 {s['p90_err_m']:.1f} m, wrong {s['wrong_fixes']}   ({time.time() - ts:.0f}s)")

    # ---- tables
    md = ["# SAN across UAV-VisLoc scenes", "",
          f"matcher {args.matcher}; map {args.map_gsd} m/px; start position {args.prior_std:.0f} m off (1-sigma); search radius "
          f"{args.radius:.0f} m; error = distance from the recorded position after the calibrated tilt and offset corrections.", "",
          "| Site | Region | Photos | Localised | Median err [m] | P90 err [m] | Max err [m] | Wrong (>60 m) | Median texture | Terrain std [m] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in site_rows:
        if r["status"] == "ok":
            md.append(f"| {r['site']} | {r['region']} | {r['photos']} | {100 * r['success']:.0f}% | {r['median_err']:.1f} | "
                      f"{r['p90_err']:.1f} | {r['max_err']:.1f} | {r['wrong']} | {r['texture_med']:.0f} | "
                      f"{r.get('terrain_std_m', float('nan')):.1f} |")
        else:
            md.append(f"| {r['site']} | {r['region']} | {r.get('photos', '')} | {r['status']} | | | | | | |")
    ok_rows = [p for p in photo_rows]
    if ok_rows:
        tex = np.array([p["texture"] for p in ok_rows])
        edges = np.quantile(tex, [0, 0.25, 0.5, 0.75, 1.0])
        md += ["", "### By how much detail the photo has (texture quartiles over all sites)", "",
               "| Texture quartile | Texture range | Photos | Localised | Median err [m] |", "|---|---|---|---|---|"]
        for q in range(4):
            sel = [p for p in ok_rows if edges[q] <= p["texture"] <= edges[q + 1] and (q == 3 or p["texture"] < edges[q + 1])]
            errs = [p["err"] for p in sel if p["ok"]]
            md.append(f"| Q{q + 1} ({'lowest' if q == 0 else 'highest' if q == 3 else 'mid'}) | {edges[q]:.0f}-{edges[q + 1]:.0f} | "
                      f"{len(sel)} | {100 * np.mean([p['ok'] for p in sel]):.0f}% | "
                      f"{(np.median(errs) if errs else float('nan')):.1f} |")
        reasons = {}
        for p in ok_rows:
            if not p["ok"]:
                key = p["reason"].split(" (")[0]
                reasons[key] = reasons.get(key, 0) + 1
        md += ["", f"No-fix reasons over all photos: {reasons}"]
    out_md = os.path.join(args.out, "all_sites_san.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n" + "\n".join(md))
    with open(os.path.join(args.out, "all_sites_san.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["site", "photo", "ok", "err", "inliers", "texture", "reason"])
        w.writeheader(); w.writerows(photo_rows)

    if photo_rows:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
        good = [r for r in site_rows if r["status"] == "ok"]
        ax[0].bar([r["site"] for r in good], [100 * r["success"] for r in good])
        ax[0].set_title("Photos localised per site [%]"); ax[0].set_ylim(0, 100); ax[0].grid(alpha=0.3, axis="y")
        tex = np.array([p["texture"] for p in photo_rows]); okv = np.array([p["ok"] for p in photo_rows])
        bins = np.quantile(tex, np.linspace(0, 1, 9))
        mid = [(bins[i] + bins[i + 1]) / 2 for i in range(8)]
        rate = [100 * okv[(tex >= bins[i]) & (tex <= bins[i + 1])].mean() for i in range(8)]
        ax[1].plot(mid, rate, "o-"); ax[1].set_xscale("log"); ax[1].set_title("Localised vs photo texture (all sites)")
        ax[1].set_xlabel("texture (Laplacian variance)"); ax[1].set_ylabel("[%]"); ax[1].grid(alpha=0.3)
        for r in good:
            e = np.sort([p["err"] for p in photo_rows if p["site"] == r["site"] and p["ok"]])
            if len(e):
                ax[2].plot(e, np.arange(1, len(e) + 1) / len(e), label=r["site"])
        ax[2].set_xlim(0, 60); ax[2].set_title("Error CDF of the fixes [m]"); ax[2].legend(fontsize=7, ncol=2); ax[2].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "all_sites_san.png"), dpi=120)
    print(f"\nSaved results/all_sites_san.md/.csv/.png   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
