"""SAN sensor-configuration table for several cameras x air vehicles (pure model, no imagery needed).

    python scripts/sensor_design_table.py --map-gsd 0.3 --bias-mg 5 [--limits results/sensor_limits.json]
    python scripts/sensor_design_table.py --speed 40 --agl 300         # a vehicle of your own

Without --limits the design limits are PLACEHOLDERS; with the file written by sensor_config_study.py they are the values
measured on real photos. Writes results/sensor_design_table.md and .csv.
"""
import argparse
import csv
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from gdnav.sensor_config import (REFERENCE_CAMERAS, REFERENCE_UAVS, SanLimits, VehicleSpec, design_table,
                                 limits_from_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-gsd", type=float, default=0.3, help="resolution of the stored satellite map [m/px]")
    ap.add_argument("--bias-mg", type=float, default=5.0, help="INS accelerometer bias (1-sigma, milli-g) for the drift limit")
    ap.add_argument("--limits", default="results/sensor_limits.json")
    ap.add_argument("--limit-level", default="strict", choices=["strict", "lenient"],
                    help="strict: keeps >= 80%% of the baseline matches; lenient: >= 50%%")
    ap.add_argument("--speed", type=float, default=None, help="add a vehicle of your own: speed [m/s] ...")
    ap.add_argument("--agl", type=float, default=None, help="... and height above ground [m]")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if os.path.exists(args.limits):
        lim = limits_from_json(args.limits, args.limit_level)
        src = (f"{args.limit_level} limits measured in {args.limits}; still placeholders: "
               f"{lim.notes.get('placeholders') or 'none'}")
    else:
        lim, src = SanLimits(), "PLACEHOLDER limits (run sensor_config_study.py to measure them)"
    vehicles = list(REFERENCE_UAVS)
    if args.speed and args.agl:
        vehicles.append(VehicleSpec(f"Custom ({args.speed:g} m/s, {args.agl:g} m)", args.speed, args.agl))
    rows = design_table(REFERENCE_CAMERAS, vehicles, args.map_gsd, args.bias_mg, lim)

    yn = lambda b: "ok" if b else "FAIL"  # noqa: E731
    md = ["# SAN sensor configurations", "",
          f"Map {args.map_gsd} m/px, INS accelerometer bias {args.bias_mg} mg (1-sigma); {src}.",
          f"Limits used: blur <= {lim.max_blur_m:.2f} m, overlap >= {lim.min_overlap:.0%}, photo GSD <= "
          + (f"{lim.max_gsd_m:.2f} m" if lim.max_gsd_m else f"{lim.max_gsd_ratio:.1f} x map GSD")
          + f" (photo GSD / map GSD below {lim.min_gsd_ratio:g}: oversampled, detail wasted), footprint >= {lim.min_footprint_m:.0f} m, "
          f"search radius <= {lim.max_search_radius_m:.0f} m. Cameras and vehicles are ASSUMPTIONS for illustration.", "",
          "| Vehicle | Camera | GSD [m] | Footprint [m] | Blur [m / px] | Overlap | GSD ratio | Max gap between fixes [s] | Blur | Overlap | Resolution | Footprint | Rate | All |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['vehicle']} | {r['camera']} | {r['gsd_m']:.3f} | {r['footprint_across_m']:.0f} x {r['footprint_along_m']:.0f} | "
                  f"{r['blur_m']:.2f} / {r['blur_px']:.1f} | {100 * r['overlap_along']:.0f}% | {r['gsd_ratio']:.2f} | "
                  f"{r['max_gap_between_fixes_s']:.0f} | {yn(r['ok_blur'])} | {yn(r['ok_overlap'])} | {yn(r['ok_resolution'])}{' (oversampled)' if r['oversampled'] else ''} | "
                  f"{yn(r['ok_footprint'])} | {yn(r['ok_rate'])} | {yn(r['ok_all'])} |")
    text = "\n".join(md)
    print(text)
    open(os.path.join(args.out, "sensor_design_table.md"), "w", encoding="utf-8").write(text + "\n")
    with open(os.path.join(args.out, "sensor_design_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
