"""Four-way ablation on a synthetic world: INS only, +TAN, +SAN, +SAN+TAN.

    python scripts/run_demo.py --seed 1 --out results

Writes a results table (markdown) and a figure. SYNTHETIC DATA ONLY - the numbers show
how the pipeline behaves, not how it will perform on real imagery and terrain.
"""
import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.pipeline import run_fusion, summarise
from gdnav.world import build_world

CONFIGS = [("A  INS only", False, False), ("B  INS + TAN", True, False),
           ("C  INS + SAN", False, True), ("D  INS + SAN + TAN", True, True)]
FLAT_WEST, FEATURELESS_EAST = 0.35, 0.30


def zone_rmse(res, size_m, skip=60):
    x = res.truth_p[:, 0]
    err = np.hypot(*(res.est_p - res.truth_p).T)
    zones = {"west (flat terrain: TAN blind)": x < FLAT_WEST * size_m,
             "middle (both available)": (x >= FLAT_WEST * size_m) & (x <= (1 - FEATURELESS_EAST) * size_m),
             "east (featureless imagery: SAN blind)": x > (1 - FEATURELESS_EAST) * size_m}
    idx = np.arange(len(err)) >= skip
    return {k: float(np.sqrt(np.mean(err[m & idx] ** 2))) if (m & idx).any() else float("nan")
            for k, m in zones.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    world = build_world(seed=args.seed, flat_west_fraction=FLAT_WEST, featureless_east_fraction=FEATURELESS_EAST)
    size_m = world.dem_true.shape[0] * world.dem_true.res
    results = []
    for label, tan, san in CONFIGS:
        t0 = time.time()
        r = run_fusion(world, use_tan=tan, use_san=san, seed=1, label=label)
        results.append(r)
        print(f"{label:20s} done in {time.time() - t0:5.1f}s")

    rows = ["| Config | RMSE [m] | CEP50 [m] | CEP95 [m] | Max [m] | SAN fixes (acc/tried, wrong) | TAN fixes (acc/tried, wrong) |",
            "|---|---|---|---|---|---|---|"]
    for r in results:
        s = summarise(r)
        rows.append(f"| {s['label']} | {s['rmse_m']:.1f} | {s['cep50_m']:.1f} | {s['cep95_m']:.1f} | {s['max_m']:.1f} | "
                    f"{s['SAN_accepted']}/{s['SAN_tried']}, {s['SAN_wrong']} | {s['TAN_accepted']}/{s['TAN_tried']}, {s['TAN_wrong']} |")
    zrows = ["", "RMSE [m] by zone:", "", "| Config | " + " | ".join(zone_rmse(results[0], size_m).keys()) + " |",
             "|---|---|---|---|"]
    for r in results:
        z = zone_rmse(r, size_m)
        zrows.append(f"| {r.label} | " + " | ".join(f"{v:.1f}" for v in z.values()) + " |")
    table = "\n".join(rows + zrows)
    print("\n" + table)
    with open(os.path.join(args.out, "demo_table.md"), "w") as f:
        f.write(f"Synthetic world, seed {args.seed}. Skips the first 60 s.\n\n{table}\n")

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    ref = world.ref_map
    ext = [0, size_m, 0, size_m]
    ax[0].imshow(ref.image, cmap="gray", extent=ext, vmin=60, vmax=200)
    ax[0].axvspan(0, FLAT_WEST * size_m, color="tab:blue", alpha=0.12, label="TAN blind (flat terrain)")
    ax[0].axvspan((1 - FEATURELESS_EAST) * size_m, size_m, color="tab:orange", alpha=0.18, label="SAN blind (featureless imagery)")
    ax[0].plot(*results[0].truth_p.T, "w-", lw=2.2, label="truth")
    ax[0].plot(*results[0].est_p.T, "r--", lw=1.2, label="INS only")
    ax[0].plot(*results[3].est_p.T, "c-", lw=1.0, label="INS+SAN+TAN")
    ax[0].set_xlim(0, size_m); ax[0].set_ylim(0, size_m)
    ax[0].set_title("Flight path (INS-only drifts off the map)"); ax[0].legend(loc="lower left", fontsize=8)
    ax[0].set_xlabel("east [m]"); ax[0].set_ylabel("north [m]")
    colors = ["tab:red", "tab:blue", "tab:green", "k"]
    for r, c in zip(results, colors):
        err = np.hypot(*(r.est_p - r.truth_p).T)
        ax[1].semilogy(np.arange(len(err)), np.maximum(err, 0.1), color=c, lw=1.3, label=r.label)
    ax[1].set_title("Position error vs time (log scale)"); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("error [m]")
    ax[1].grid(True, which="both", alpha=0.3); ax[1].legend()
    fig.suptitle("gdnav: GNSS-denied navigation testbed - SYNTHETIC data (upper-bound behaviour, not real-world accuracy)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "demo_summary.png"), dpi=130)
    print("saved", os.path.join(args.out, "demo_summary.png"))


if __name__ == "__main__":
    main()
