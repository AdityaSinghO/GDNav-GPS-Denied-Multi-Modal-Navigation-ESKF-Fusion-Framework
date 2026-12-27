"""INS + SAN + TAN fusion on a REAL UAV-VisLoc flight.

    python scripts/run_real_fusion.py --root "C:\\...\\UAV_VisLoc_dataset" --site 03 --matcher lightglue --map-gsd 0.5 \\
        [--dem "C:\\...\\DEM\\<tile>.tif"] [--segment all] [--seeds 3] [--bias-mg 1 5 20]

Real: flight track, drone photos, satellite map, DEM.  Simulated: IMU (accelerometer bias/noise) and the barometer +
radar-altimeter terrain signal. Compares  A: INS only | B: + TAN | C: + SAN | D: + SAN + TAN  (B and D need --dem).
--bias-mg takes several values: one table per accelerometer bias (in milli-g, 1-sigma): ~1 tactical-ish, 5-20 MEMS-ish.
The first run calibrates and saves results/calib_site<NN>.json; later runs reuse it (use --recalibrate to redo).
"""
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

from gdnav.dem import DEM
from gdnav.pipeline import summarise
from gdnav.realrun import RealFusionConfig, build_real_run, flight_segments, run_real_fusion
from gdnav.visloc import attach_dem, load_site
from gdnav.visloc_eval import calibrate, calibration_from_json, calibration_to_json, make_matcher


def nanmed(x):
    x = [v for v in x if np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--site", default="03")
    ap.add_argument("--dem", default=None, help="Copernicus tile (.tif): gives height above ground and enables TAN")
    ap.add_argument("--matcher", default="lightglue", choices=["sift", "lightglue"])
    ap.add_argument("--keypoints", type=int, default=4096)
    ap.add_argument("--map-gsd", type=float, default=0.5)
    ap.add_argument("--cache-dir", default="cache", help="where the resampled satellite map is kept")
    ap.add_argument("--segment", default=None, help="which continuous stretch (index), or 'all'; default: the longest")
    ap.add_argument("--max-photos", type=int, default=None, help="use only the first N photos of the segment")
    ap.add_argument("--seeds", type=int, default=1, help="repeat with different simulated IMU biases")
    ap.add_argument("--bias-mg", type=float, nargs="+", default=[1.0],
                    help="accelerometer turn-on bias, 1-sigma, milli-g; several values give one table each")
    ap.add_argument("--san-every", type=int, default=1, help="use every n-th photo for SAN")
    ap.add_argument("--n-calib", type=int, default=40)
    ap.add_argument("--k-min", type=float, default=1.8e-4)
    ap.add_argument("--k-max", type=float, default=3.5e-4)
    ap.add_argument("--k-steps", type=int, default=3)
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--agl-mode", default="dem", choices=["dem", "const"],
                    help="photo height above ground: from the DEM per photo, or one robust median (use const if the "
                    "DEM-derived heights look erratic)")
    ap.add_argument("--tan-window-s", type=float, default=60.0, help="terrain profile length (shorter suits short stretches)")
    ap.add_argument("--tan-period-s", type=float, default=30.0, help="seconds between terrain-matching attempts")
    ap.add_argument("--san-jump-m", type=float, default=40.0, help="SAN corrections bigger than this need more inliers")
    ap.add_argument("--san-jump-inliers", type=int, default=40)
    ap.add_argument("--photo-downscale", type=float, default=1.0, help="shrink photos before matching (try 3)")
    ap.add_argument("--device", type=str, default=None, help="Compute device for LightGlue (default: auto-detect CUDA).")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    print(f"Loading site {args.site} ...")
    site = load_site(args.root, args.site, args.map_gsd, cache_dir=args.cache_dir)
    dem = None
    if args.dem:
        dem = DEM.from_geotiff(args.dem, site.frame, res=30.0, extent_m=25000.0)
        attach_dem(site, dem)
        site.agl_mode = args.agl_mode
        print(f"  DEM attached: terrain under the flight {site.ground.min():.0f}-{site.ground.max():.0f} m "
              f"(std {site.ground.std():.1f} m)")
    else:
        print("  no --dem: running A and C only (TAN needs terrain data)")
    matcher = make_matcher(args.matcher, args.keypoints, device=args.device)

    cal_path = os.path.join(args.out, f"calib_site{args.site}.json")
    if os.path.exists(cal_path) and not args.recalibrate:
        cal = calibration_from_json(cal_path)
        print(f"Reusing calibration from {cal_path}")
        if dem is not None and cal.agl_mode != site.agl_mode:
            print(f"  height-above-ground mode follows the calibration: '{cal.agl_mode}'")
            site.agl_mode = cal.agl_mode
    else:
        print("Calibrating (photo scale, yaw convention, map-vs-GPS offset) ...")
        k_grid = tuple(float(x) for x in np.geomspace(args.k_min, args.k_max, args.k_steps))
        cal = calibrate(site, matcher=matcher, n_frames=args.n_calib, k_grid=k_grid,
                        hypotheses="csv" if args.matcher == "lightglue" else "grid", verbose=True)
        calibration_to_json(cal, cal_path)
    print(f"  yaw = {cal.sign:+d} x {cal.yaw_source} + {cal.offset_deg:.1f} deg; GSD = {cal.k_gsd:.3e} x height; "
          f"offset {cal.describe_offset()}")

    segs = flight_segments(site.t)
    print(f"Flight has {len(segs)} continuous stretches of >= 30 photos: {[len(s) for s in segs]}")
    cfg = RealFusionConfig(san_every=args.san_every, photo_downscale=args.photo_downscale, tan_window_s=args.tan_window_s, tan_period_s=args.tan_period_s,
                           san_jump_m=args.san_jump_m, san_jump_min_inliers=args.san_jump_inliers)
    configs = [("A  INS only", False, False), ("C  INS + SAN", False, True)]
    if dem is not None:
        configs = [("A  INS only", False, False), ("B  INS + TAN", True, False),
                   ("C  INS + SAN", False, True), ("D  INS + SAN + TAN", True, True)]
    seg_list = range(len(segs)) if args.segment == "all" else [None if args.segment is None else int(args.segment)]

    frame_cache = {}
    tables, first, first_rr, path_km, plot_bias = [], {}, None, 0.0, args.bias_mg[0]
    for bias_mg in args.bias_mg:
        per = {c[0]: [] for c in configs}
        n_runs = 0
        for seg in seg_list:
            for sd in range(args.seeds):
                rr = build_real_run(site, cal, dem, segment=seg, seed=sd, bias_std=bias_mg * 9.81e-3,
                                    max_photos=args.max_photos)
                if first_rr is None:
                    tr = rr.truth
                    path_km = float(np.sum(np.hypot(*np.diff(tr.p, axis=0).T))) / 1000
                    print(f"Segment {seg}: {len(rr.photo_idx)} photos, {tr.t[-1] / 60:.1f} min, {path_km:.1f} km "
                          f"(smoothed-track check: {rr.track_dev_m:.2f} m)")
                n_runs += 1
                for label, tan, san in configs:
                    ts = time.time()
                    res = run_real_fusion(rr, use_tan=tan, use_san=san, cfg=cfg, matcher=matcher, seed=sd, label=label,
                                          frame_cache=frame_cache)
                    s_ = summarise(res, skip=int(60 / rr.truth.dt), wrong_fix_m=cfg.wrong_fix_m)
                    per[label].append(s_)
                    for e in res.events:
                        if e.accepted and np.isfinite(e.err_m) and e.err_m > cfg.wrong_fix_m:
                            print(f"      !! accepted WRONG {e.kind} fix: segment {seg}, step {e.k}, error {e.err_m:.0f} m, "
                                  f"{e.n_inliers} inliers, jump from the filter's estimate {e.innov_m:.0f} m")
                    if bias_mg == plot_bias and label not in first:
                        first[label] = res
                        first_rr = first_rr or rr
                    print(f"  bias {bias_mg:g} mg  segment {seg} seed {sd} {label:20s}: RMSE {s_['rmse_m']:8.1f} m   "
                          f"CEP50 {s_['cep50_m']:8.1f}   CEP95 {s_['cep95_m']:8.1f}   max {s_['max_m']:8.1f}   "
                          f"({time.time() - ts:.0f}s)")
        rows = [f"### accelerometer bias {bias_mg:g} mg (1-sigma), {n_runs} run(s)", "",
                "| Config | RMSE [m] | CEP50 [m] | CEP95 [m] | Max [m] | SAN fixes acc/tried (wrong), median err | "
                "TAN fixes acc/tried (wrong), median err |", "|---|---|---|---|---|---|---|"]
        for label, _, _ in configs:
            med = lambda key: nanmed([x[key] for x in per[label]])  # noqa: E731
            tot = lambda key: int(sum(x[key] for x in per[label]))  # noqa: E731
            rows.append(f"| {label} | {med('rmse_m'):.1f} | {med('cep50_m'):.1f} | {med('cep95_m'):.1f} | {med('max_m'):.1f} | "
                        f"{tot('SAN_accepted')}/{tot('SAN_tried')} ({tot('SAN_wrong')}), {med('SAN_med_err'):.1f} m | "
                        f"{tot('TAN_accepted')}/{tot('TAN_tried')} ({tot('TAN_wrong')}), {med('TAN_med_err'):.1f} m |")
        tables.append("\n".join(rows))

    head = (f"# Real-flight fusion - site {args.site}\n\n{len(first_rr.photo_idx)} photos in the first stretch "
            f"({first_rr.truth.t[-1] / 60:.1f} min, {path_km:.1f} km); matcher {args.matcher}. Medians of the error "
            f"statistics over runs (stretches x seeds); fix counts summed; fix errors are medians vs the smoothed truth. "
            f"Real track/photos/map/DEM; simulated IMU and terrain sensor.\n\n")
    text = head + "\n\n".join(tables)
    print("\n" + text)
    tag = f"_{args.tag}" if args.tag else ""
    out_md = os.path.join(args.out, f"fusion_site{args.site}{tag}.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ref = site.ref
    h, w = ref.image.shape
    step = max(1, max(h, w) // 1400)
    ext = [ref.e0 - ref.gsd / 2, ref.e0 + (w - 0.5) * ref.gsd, ref.n0 - (h - 0.5) * ref.gsd, ref.n0 + ref.gsd / 2]
    ax[0].imshow(ref.image[::step, ::step], cmap="gray", extent=ext)
    a_res = first[configs[0][0]]
    best = first[configs[-1][0]]
    ax[0].plot(*a_res.truth_p.T, "w-", lw=2, label="truth")
    ax[0].plot(*a_res.est_p.T, "r--", lw=1, label="INS only")
    ax[0].plot(*best.est_p.T, "c-", lw=1, label=configs[-1][0].strip())
    ax[0].set_xlim(a_res.truth_p[:, 0].min() - 500, a_res.truth_p[:, 0].max() + 500)
    ax[0].set_ylim(a_res.truth_p[:, 1].min() - 500, a_res.truth_p[:, 1].max() + 500)
    ax[0].legend(fontsize=8); ax[0].set_title("First flight stretch on the satellite map")
    for (label, _, _), c in zip(configs, ["tab:red", "tab:blue", "tab:green", "k"]):
        r = first[label]
        err = np.hypot(*(r.est_p - r.truth_p).T)
        ax[1].semilogy(first_rr.truth.t, np.maximum(err, 0.5), color=c, lw=1.2, label=label)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position error [m]"); ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(); ax[1].set_title(f"Position error vs time (bias {plot_bias:g} mg)")
    fig.suptitle(f"gdnav on real UAV-VisLoc flight, site {args.site} (simulated IMU and terrain sensor)", fontsize=10)
    fig.tight_layout()
    out_png = os.path.join(args.out, f"fusion_site{args.site}{tag}.png")
    fig.savefig(out_png, dpi=120)
    print(f"\nSaved {out_md} and {out_png}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
