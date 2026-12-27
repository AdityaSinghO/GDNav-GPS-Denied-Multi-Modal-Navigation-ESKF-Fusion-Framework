"""How much does SAN depend on the camera? Degrade REAL photos in controlled ways and measure the matcher.

    python scripts/sensor_config_study.py --root "C:\\...\\UAV_VisLoc_dataset" --site 03 --matcher lightglue --map-gsd 0.5

For ~80 photos the same prior error is reused for every variant, so differences come from the camera only:
  resolution     photo downscaled by 1.5 ... 8x         (coarser GSD: cheaper sensor / higher altitude)
  field of view  centre crop to 80 ... 30 %             (smaller footprint, same GSD)
  motion blur    2 ... 16 decoded px along the flight direction (exposure too long for the speed)
  noise          Gaussian sigma 10 ... 60
  IR proxy       inverted / low-contrast / equalised-inverted  (STAND-INS for infrared; the dataset has no IR)
Writes results/sensor_study_site<NN>.md/.png and results/sensor_limits.json (the thresholds the design model uses).
"""
import argparse
import json
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.degrade import add_noise, centre_crop, downscale, ir_proxy, motion_blur
from gdnav.san import SceneLocalizer
from gdnav.visloc import attach_dem, load_site, read_drone_gray
from gdnav.visloc_eval import calibrate, calibration_from_json, calibration_to_json, make_matcher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--site", default="03")
    ap.add_argument("--dem", default=None)
    ap.add_argument("--agl-mode", default="dem", choices=["dem", "const"])
    ap.add_argument("--matcher", default="lightglue", choices=["sift", "lightglue"])
    ap.add_argument("--keypoints", type=int, default=4096)
    ap.add_argument("--map-gsd", type=float, default=0.5)
    ap.add_argument("--reduce", type=int, default=4)
    ap.add_argument("--n-photos", type=int, default=80)
    ap.add_argument("--prior-std", type=float, default=50.0)
    ap.add_argument("--radius", type=float, default=150.0)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--quick", action="store_true", help="fewer levels (smoke test)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    site = load_site(args.root, args.site, args.map_gsd, cache_dir=args.cache_dir)
    if args.dem:
        from gdnav.dem import DEM
        attach_dem(site, DEM.from_geotiff(args.dem, site.frame, res=30.0, extent_m=25000.0))
        site.agl_mode = args.agl_mode
    matcher = make_matcher(args.matcher, args.keypoints)
    cal_path = os.path.join(args.out, f"calib_site{args.site}.json")
    if os.path.exists(cal_path):
        cal = calibration_from_json(cal_path)
        print(f"Reusing calibration {cal_path}")
    else:
        cal = calibrate(site, matcher=matcher, n_frames=40, k_grid=(1.8e-4, 2.5e-4, 3.5e-4),
                        hypotheses="csv" if args.matcher == "lightglue" else "grid", verbose=True)
        calibration_to_json(cal, cal_path)

    loc = SceneLocalizer(site.ref, matcher, min_inliers=15, max_scale_dev=0.2, max_rot_deg=25.0)
    idx = np.unique(np.linspace(0, len(site) - 1, args.n_photos).round().astype(int))
    rng = np.random.default_rng(0)
    base = {int(i): read_drone_gray(site.paths[i], args.reduce) for i in idx}
    priors = {int(i): rng.normal(0, args.prior_std, 2) for i in idx}
    agl = site.agl()

    def run(make_frame, gsd_mult=1.0):
        ok, errs, wrong = set(), [], 0
        for i in idx:
            i = int(i)
            hd_deg = cal.heading_deg(site, i)
            off = cal.offset_vector(hd_deg)
            tl = site.tilt_disp(i, hd_deg) if cal.tilt else np.zeros(2)
            frame = make_frame(base[i])
            g = cal.k_gsd * agl[i] * args.reduce * gsd_mult
            fix = loc.localize(frame, g, np.radians(hd_deg), site.pos[i] + off + tl + priors[i], args.radius)
            if fix is not None:
                e = float(np.hypot(*(fix.position - tl - off - site.pos[i])))
                ok.add(i); errs.append(e); wrong += e > 60.0
        return dict(ok=ok, success=len(ok) / len(idx), median_err=float(np.median(errs)) if errs else float("nan"), wrong=int(wrong))

    g0 = float(np.median(cal.k_gsd * agl[idx] * args.reduce))
    h0, w0 = next(iter(base.values())).shape
    print(f"Baseline photo: {w0}x{h0} px decoded, GSD {g0:.3f} m/px (decoded), footprint {w0 * g0:.0f} x {h0 * g0:.0f} m, "
          f"map {args.map_gsd} m/px")
    b = run(lambda im: im)
    print(f"baseline: success {100 * b['success']:.0f}%  median error {b['median_err']:.1f} m")

    q = args.quick
    sweeps = {
        "resolution (downscale x)": [("x%.1f" % f, f, (lambda im, f=f: downscale(im, f)), f) for f in ([2, 4] if q else [1.5, 2, 3, 4, 6, 8])],
        "field of view (centre crop)": [("%d%%" % int(100 * c), c, (lambda im, c=c: centre_crop(im, c)), 1.0) for c in ([0.6] if q else [0.8, 0.6, 0.45, 0.3])],
        "motion blur (decoded px)": [("%d px" % L, L, (lambda im, L=L: motion_blur(im, L)), 1.0) for L in ([4] if q else [2, 4, 8, 16])],
        "noise (sigma)": [("%d" % s_, s_, (lambda im, s_=s_: add_noise(im, s_, np.random.default_rng(1))), 1.0) for s_ in ([20] if q else [10, 20, 40, 60])],
        "IR proxy": [(k, k, (lambda im, k=k: ir_proxy(im, k)), 1.0) for k in ["invert", "lowcontrast", "equalize_invert"]],
    }
    rows = []
    for name, variants in sweeps.items():
        for label, level, fn, gmult in variants:
            r = run(fn, gmult)
            retained = len(r["ok"] & b["ok"]) / max(1, len(b["ok"]))
            rows.append((name, label, level, r["success"], retained, r["median_err"], r["wrong"]))
            print(f"  {name:28s} {label:>14s}: success {100 * r['success']:4.0f}%  retained {100 * retained:4.0f}%  "
                  f"median err {r['median_err']:5.1f} m  wrong {r['wrong']}")

    def last_ok(name, thr):                  # the last tested level that keeps >= thr of the baseline's successes
        best = None
        for (nm, label, level, succ, ret, med, wr) in rows:
            if nm == name and ret >= thr:
                best = level
        return best

    limits = {}
    for level_name, thr in (("strict", 0.8), ("lenient", 0.5)):
        d = {}
        f_res = last_ok("resolution (downscale x)", thr)
        if f_res is not None:
            d["max_gsd_m"] = float(g0 * f_res)
        c_fov = last_ok("field of view (centre crop)", thr)
        if c_fov is not None:
            d["min_footprint_m"] = float(min(w0, h0) * g0 * c_fov)
        L_blur = last_ok("motion blur (decoded px)", thr)
        if L_blur is not None:
            d["max_blur_m"] = float(L_blur * g0)
        n_ok = last_ok("noise (sigma)", thr)
        if n_ok is not None:
            d["max_noise_sigma"] = float(n_ok)
        limits[level_name] = d
    res_rows = [(r[2], r[3]) for r in rows if r[0] == "resolution (downscale x)"]
    if res_rows:
        limits["best_photo_downscale"] = float(max(res_rows, key=lambda t: t[1])[0])
    limits["baseline_success"] = b["success"]
    limits["map_gsd_m"] = args.map_gsd
    limits["note"] = (f"measured on site {args.site}, {len(idx)} photos; strict = last tested level keeping >= 80% of the "
                      "baseline's successful photos, lenient >= 50% (a limit absent from the file was never reached "
                      "within the tested range)")
    json.dump(limits, open(os.path.join(args.out, "sensor_limits.json"), "w", encoding="utf-8"), indent=1)

    md = [f"# SAN sensitivity to the camera - site {args.site}", "",
          f"{len(idx)} photos, matcher {args.matcher}, map {args.map_gsd} m/px, baseline photo GSD {g0:.3f} m/px "
          f"(decoded), baseline success {100 * b['success']:.0f}% / median error {b['median_err']:.1f} m.", "",
          "IR rows are STAND-INS (inverted / low-contrast photos), not thermal imagery.", "",
          "| Degradation | Level | Success | Still matched (of baseline successes) | Median error [m] | Wrong fixes |",
          "|---|---|---|---|---|---|"]
    for (nm, label, level, succ, ret, med, wr) in rows:
        md.append(f"| {nm} | {label} | {100 * succ:.0f}% | {100 * ret:.0f}% | {med:.1f} | {wr} |")
    md += ["", "Measured limits (strict: keeps >= 80% of baseline successes; lenient: >= 50%; a missing entry was never reached):",
           "", "```", json.dumps(limits, indent=1), "```"]
    out_md = os.path.join(args.out, f"sensor_study_site{args.site}.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for a, name in zip(ax, ["resolution (downscale x)", "field of view (centre crop)", "motion blur (decoded px)", "noise (sigma)"]):
        pts = [(level, succ) for (nm, label, level, succ, ret, med, wr) in rows if nm == name]
        if pts:
            a.plot([p[0] for p in pts], [100 * p[1] for p in pts], "o-")
        a.axhline(100 * b["success"], color="gray", ls="--")
        a.set_title(name, fontsize=9); a.set_ylabel("photos localised [%]"); a.set_ylim(0, 100); a.grid(alpha=0.3)
    fig.tight_layout()
    out_png = os.path.join(args.out, f"sensor_study_site{args.site}.png")
    fig.savefig(out_png, dpi=120)
    print(f"\nSaved {out_md}, {out_png} and sensor_limits.json   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
