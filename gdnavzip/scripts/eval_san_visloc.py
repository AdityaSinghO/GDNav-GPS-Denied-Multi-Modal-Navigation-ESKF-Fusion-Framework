"""Evaluate Scene Aided Navigation on REAL UAV-VisLoc photos.

    python scripts/eval_san_visloc.py --root "C:\\Downloads\\Programming\\Datasets\\UAV_VisLoc_dataset" --site 01

What it does
  1. loads the site (CSV + satellite map resampled to a metric grid + photo list)
  2. CALIBRATES, from the data: photo GSD and yaw convention (neither is documented)
  3. localises ~40 photos from a deliberately wrong starting position (default 100 m off)
     and compares every fix with the photo's recorded GPS position
  4. writes results/visloc_site<NN>_san.md and .png

Site 09 (4 satellite tiles) is not supported yet. Start with 01 (flat, textured), then try others.
"""
import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):          # avoid Windows console encoding crashes
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.visloc import load_site
from gdnav.visloc_eval import calibrate, evaluate_san, make_matcher, summarise_records, tilt_analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the UAV_VisLoc_dataset folder")
    ap.add_argument("--site", default="01")
    ap.add_argument("--map-gsd", type=float, default=1.0, help="metres/pixel used for matching (default 1.0)")
    ap.add_argument("--reduce", type=int, default=4, choices=[1, 2, 4, 8], help="decode photos at 1/N size")
    ap.add_argument("--n-calib", type=int, default=12)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--prior-std", type=float, default=50.0, help="1-sigma of the wrong starting position [m]")
    ap.add_argument("--radius", type=float, default=200.0, help="search radius around the prior [m]")
    ap.add_argument("--dem", default=None, help="optional Copernicus DEM tile (.tif): gives height ABOVE GROUND, "
                    "which sets the photo scale; the CSV height is altitude above sea level")
    ap.add_argument("--matcher", default="sift", choices=["sift", "lightglue"],
                    help="sift = CPU baseline; lightglue needs torch + the lightglue package")
    ap.add_argument("--rotations", type=int, default=None,
                    help="heading hypotheses tried during calibration (default 1 for sift, 12 for lightglue)")
    ap.add_argument("--heading-hyp", default=None, choices=["grid", "csv"],
                    help="calibration headings: grid (evenly spaced) or csv (use Phi1/Phi2/course); default grid for "
                    "sift, csv for lightglue")
    ap.add_argument("--k-min", type=float, default=1e-5, help="smallest photo-GSD guess (m/px per metre of height)")
    ap.add_argument("--k-max", type=float, default=2.0e-3)
    ap.add_argument("--k-steps", type=int, default=9)
    ap.add_argument("--keypoints", type=int, default=4096, help="SuperPoint keypoints per image (lightglue)")
    ap.add_argument("--wrong-m", type=float, default=60.0,
                    help="a fix further than this from the recorded position counts as wrong (the dataset's own "
                    "GPS-vs-map agreement is only ~20-40 m, so 30 m would be too strict)")
    ap.add_argument("--no-tilt", action="store_true", help="do not correct for camera tilt (for comparison)")
    ap.add_argument("--agl-mode", default="dem", choices=["dem", "const"],
                    help="photo height above ground: from the DEM per photo, or one robust median (use const if the "
                    "DEM-derived heights look erratic)")
    ap.add_argument("--photo-downscale", type=float, default=1.0, help="shrink photos before matching (try 3)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    matcher = make_matcher(args.matcher, args.keypoints)
    rotations = args.rotations or 12
    heading_hyp = args.heading_hyp or ("grid" if args.matcher == "sift" else "csv")
    k_grid = tuple(float(x) for x in np.geomspace(args.k_min, args.k_max, args.k_steps))
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    print(f"Loading site {args.site} (resampling the satellite map to {args.map_gsd} m/px; this can take a minute)...")
    site = load_site(args.root, args.site, args.map_gsd)
    h, w = site.ref.image.shape
    print(f"  {len(site)} photos; map {w}x{h} px = {w * args.map_gsd / 1000:.1f} x {h * args.map_gsd / 1000:.1f} km; "
          f"photo heights {site.height.min():.0f}-{site.height.max():.0f} m   ({time.time() - t0:.0f}s)")

    if args.dem:
        from gdnav.dem import DEM
        from gdnav.visloc import attach_dem
        dem = DEM.from_geotiff(args.dem, site.frame, res=30.0, extent_m=25000.0)
        attach_dem(site, dem)
        site.agl_mode = args.agl_mode
        print(f"  DEM attached: terrain under the flight path {site.ground.min():.0f}-{site.ground.max():.0f} m "
              f"(std {site.ground.std():.1f} m); height above ground {site.agl().min():.0f}-{site.agl().max():.0f} m")
    else:
        print("  (no --dem given: using the CSV height as-is. Fine near sea level, wrong at high-altitude sites "
              "such as 05 Yunnan.)")
    print("Calibrating photo GSD and yaw convention from the data...")
    cal = calibrate(site, matcher=matcher, n_frames=args.n_calib, reduce=args.reduce, k_grid=k_grid,
                    rotation_steps=rotations, hypotheses=heading_hyp, tilt=not args.no_tilt)
    print(f"  -> yaw = {cal.sign:+d} x {cal.yaw_source} + {cal.offset_deg:.1f} deg (spread {cal.spread_deg:.1f} deg), "
          f"GSD = {cal.k_gsd:.3e} x height  ({cal.n_used} photos used)")
    print(f"  -> map-vs-recorded-GPS offset {cal.describe_offset()}")
    if cal.spread_deg > 15:
        print("  WARNING: yaw spread is large; the heading convention was not pinned down cleanly.")

    print(f"Localising {args.n_eval} photos from a start position ~{args.prior_std:.0f} m off...")
    rec = evaluate_san(site, cal, matcher=matcher, n_frames=args.n_eval, reduce=args.reduce, prior_std=args.prior_std, radius=args.radius,
                        photo_downscale=args.photo_downscale)
    s = summarise_records(rec, args.wrong_m)
    tilt = tilt_analysis(site, rec)
    reasons = {}
    for r in rec:
        if not r["ok"]:
            reasons[r["reason"].split(" (")[0]] = reasons.get(r["reason"].split(" (")[0], 0) + 1

    md = [f"# SAN on real UAV-VisLoc photos - site {args.site}", "",
          f"- photos tried: {s['photos']}, fixes: {s['fixes']} ({100 * s['success_rate']:.0f}%)",
          f"- start-position error (the prior): median {s['median_prior_err_m']:.0f} m",
          f"- constant map-vs-recorded-GPS offset removed, {cal.describe_offset()}",
          f"- camera-tilt correction: {'ON' if cal.tilt else 'off'}",
          f"- fix error vs recorded GPS after the corrections: median {s['median_err_m']:.1f} m, 90th percentile "
          f"{s['p90_err_m']:.1f} m, max {s['max_err_m']:.1f} m (no corrections at all: median {s['median_raw_err_m']:.1f} m)",
          f"- wrong fixes (> {args.wrong_m:.0f} m off): {s['wrong_fixes']}",
          f"- no-fix reasons: {reasons or 'none'}",
          f"- calibration: yaw = {cal.sign:+d} x {cal.yaw_source} + {cal.offset_deg:.1f} deg; "
          f"GSD = {cal.k_gsd:.3e} x height; map gsd {args.map_gsd} m/px; photos decoded at 1/{args.reduce}",
          ]
    if tilt:
        md.append(f"- camera-tilt check on {tilt['n']} fixes: mean discrepancy forward {tilt['mean_forward_m']:+.1f} m "
                  f"(std {tilt['std_forward_m']:.1f}), right {tilt['mean_right_m']:+.1f} m (std {tilt['std_right_m']:.1f}); "
                  + "; ".join(f"{k}: r={v[0]:+.2f}, slope={v[1]:+.2f}" for k, v in tilt.items() if "~" in k)
                  + (f"; residual after tilt model: forward std {tilt['resid_forward_std_m']:.1f} m, "
                     f"right std {tilt['resid_right_std_m']:.1f} m" if "resid_forward_std_m" in tilt else ""))
    md += ["", "Note: the recorded GPS is itself only metre-level accurate, so errors of a few metres are at the noise floor."]
    out_md = os.path.join(args.out, f"visloc_site{args.site}_san.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n" + "\n".join(md))

    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ref = site.ref
    ext = [ref.e0 - ref.gsd / 2, ref.e0 + (w - 0.5) * ref.gsd, ref.n0 - (h - 0.5) * ref.gsd, ref.n0 + ref.gsd / 2]
    step = max(1, max(h, w) // 1500)
    ax[0].imshow(ref.image[::step, ::step], cmap="gray", extent=ext)
    ax[0].plot(*site.pos.T, ".", color="yellow", ms=2, label="all photos")
    good = [r for r in rec if r["ok"]]
    bad = [r for r in rec if not r["ok"]]
    if good:
        p = np.array([r["true"] for r in good])
        sc = ax[0].scatter(p[:, 0], p[:, 1], c=[min(r["err"], 30) for r in good], cmap="RdYlGn_r", s=28, vmin=0, vmax=30,
                           edgecolors="k", linewidths=0.4, label="fix (colour = error, capped at 30 m)")
        fig.colorbar(sc, ax=ax[0], shrink=0.6, label="error [m]")
    if bad:
        p = np.array([r["true"] for r in bad])
        ax[0].plot(p[:, 0], p[:, 1], "rx", ms=7, label="no fix")
    ax[0].set_title(f"Site {args.site}: {s['fixes']}/{s['photos']} photos localised"); ax[0].legend(fontsize=7, loc="upper right")
    ax[0].set_xlabel("east [m]"); ax[0].set_ylabel("north [m]")
    if good:
        errs = np.array([r["err"] for r in good])
        ax[1].hist(np.clip(errs, 0, 60), bins=30, color="tab:green")
        ax[1].axvline(np.median(errs), color="k", ls="--", label=f"median {np.median(errs):.1f} m")
        ax[1].set_xlabel("fix error vs recorded GPS [m] (clipped at 60)"); ax[1].set_ylabel("photos"); ax[1].legend()
    ax[1].set_title("Error distribution")
    fig.tight_layout()
    out_png = os.path.join(args.out, f"visloc_site{args.site}_san.png")
    fig.savefig(out_png, dpi=120)
    print(f"\nSaved {out_md} and {out_png}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
