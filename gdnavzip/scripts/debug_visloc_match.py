"""Diagnose why real drone photos do / don't match the satellite map.

For a few photos it tries many photo scales (and, for learned matchers, many headings) at the photo's TRUE
position - no search, no prior error - and prints SIFT/LightGlue matches and RANSAC inliers for each. It saves a
picture: [drone photo] | [photo warped to the best scale/heading] | [satellite map around the true position].

    python scripts/debug_visloc_match.py --root "C:\\...\\UAV_VisLoc_dataset" --site 01 --dem data/dem/<tile>.tif
    python scripts/debug_visloc_match.py ... --matcher lightglue          # needs torch + lightglue
"""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gdnav.san import normalise_frame
from gdnav.visloc import attach_dem, load_site, read_drone_gray
from gdnav.visloc_eval import make_matcher, wrap180


def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE to improve contrast in uneven lighting."""
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--site", default="01")
    ap.add_argument("--dem", default=None)
    ap.add_argument("--map-gsd", type=float, default=1.0)
    ap.add_argument("--reduce", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--photos", type=int, default=3)
    ap.add_argument("--matcher", default="sift", choices=["sift", "lightglue"])
    ap.add_argument("--rotations", type=int, default=None, help="headings tried (default 1 for sift, 12 for lightglue)")
    ap.add_argument("--k-min", type=float, default=1e-5)
    ap.add_argument("--k-max", type=float, default=2.0e-3)
    ap.add_argument("--k-steps", type=int, default=10)
    ap.add_argument("--keypoints", type=int, default=4096, help="SuperPoint keypoints per image (lightglue)")
    ap.add_argument("--agl-mode", default="dem", choices=["dem", "const"],
                    help="photo height above ground: from the DEM per photo, or one robust median (use const if the "
                    "DEM-derived heights look erratic)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rotations = args.rotations or 12
    hyps = np.arange(rotations) * (360.0 / rotations)

    site = load_site(args.root, args.site, args.map_gsd)
    if args.dem:
        from gdnav.dem import DEM
        attach_dem(site, DEM.from_geotiff(args.dem, site.frame, res=30.0, extent_m=25000.0))
        site.agl_mode = args.agl_mode
    matcher = make_matcher(args.matcher, args.keypoints)
    ref = site.ref
    print(f"site {args.site}: {len(site)} photos, map {ref.image.shape[1]}x{ref.image.shape[0]} px at {ref.gsd} m/px; "
          f"matcher {args.matcher}, {rotations} heading hypotheses")
    k_grid = np.geomspace(args.k_min, args.k_max, args.k_steps)

    for idx in np.unique(np.linspace(len(site) * 0.1, len(site) * 0.9, args.photos).astype(int)):
        gray = read_drone_gray(site.paths[idx], args.reduce)
        # Apply CLAHE to improve contrast under uneven lighting / seasonal appearance gaps
        gray = apply_clahe(gray)
        agl = float(site.agl()[idx])
        print(f"\n=== photo {idx}: {os.path.basename(site.paths[idx])}, decoded {gray.shape[1]}x{gray.shape[0]}, "
              f"height {site.height[idx]:.0f} m, above-ground used {agl:.0f} m ===")
        print(f"{'GSD@full-res':>12s} {'footprint':>10s} {'heading':>8s} {'matches':>8s} {'inliers':>8s} {'scale':>6s} {'rot':>6s} {'err m':>7s} {'dE':>7s} {'dN':>7s}")
        best = None
        for k in k_grid:
            g = k * agl * args.reduce
            row = None
            for h in hyps:
                q, mask, c = normalise_frame(gray, np.radians(h), g, ref.gsd)
                half = 120.0 + 0.5 * np.hypot(*q.shape) * ref.gsd
                crop, (c0, r0) = ref.crop(site.pos[idx][0], site.pos[idx][1], half)
                if min(crop.shape) < 20 or min(q.shape) < 20 or min(crop.shape) < min(q.shape):
                    continue
                p_q, p_r = matcher.match(q, crop, mask)
                inl, scale, rot, err, dE, dN = 0, np.nan, np.nan, np.nan, np.nan, np.nan
                if len(p_q) >= 4:
                    M, m = cv2.estimateAffinePartial2D(p_q, p_r, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000)
                    if M is not None:
                        scale = float(np.hypot(M[0, 0], M[1, 0])); rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                        if 0.2 <= scale <= 5.0:          # ignore degenerate fits (everything collapsed to a point)
                            inl = int(m.sum())
                            cx, cy = M @ np.array([c[0], c[1], 1.0])
                            e, n = ref.pix_to_enu(c0 + cx, r0 + cy)
                            dE, dN = float(e - site.pos[idx][0]), float(n - site.pos[idx][1])
                            err = float(np.hypot(dE, dN))
                cand = (inl, h, len(p_q), scale, rot, err, q, dE, dN)
                if row is None or inl > row[0]:
                    row = cand
            if row is None:
                print(f"{k * agl:12.3f}   (skipped: query larger than the map crop, or too small)")
                continue
            inl, h, nm, scale, rot, err, q, dE, dN = row
            full_gsd = k * agl
            print(f"{full_gsd:12.3f} {gray.shape[1] * args.reduce * full_gsd:9.0f}m {h:7.0f}d {nm:8d} {inl:8d} {scale:6.2f} {rot:6.1f} {err:7.1f} {dE:7.1f} {dN:7.1f}")
            if best is None or inl > best[0]:
                best = (inl, k, q, err, wrap180(h + rot) if np.isfinite(rot) else np.nan, scale)
        if best is None:
            continue
        inl, k, q, err, psi, scale = best
        print(f"  best: {inl} inliers at GSD {k * agl:.3f} m/px (position error {err:.1f} m)")
        if np.isfinite(psi):
            print(f"  fitted photo heading {psi % 360:.0f} deg   |  CSV: Phi1 {site.phi1[idx]:.0f}, Phi2 {site.phi2[idx]:.0f}, "
                  f"track course {site.course[idx]:.0f}")
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
        ax[0].imshow(gray, cmap="gray"); ax[0].set_title(f"drone photo {idx} (decoded 1/{args.reduce})")
        ax[1].imshow(q, cmap="gray"); ax[1].set_title(f"photo at map resolution (GSD {k * agl:.3f} m/px), best heading")
        crop, _ = ref.crop(site.pos[idx][0], site.pos[idx][1], 400.0)
        ax[2].imshow(crop, cmap="gray")
        ax[2].set_title("satellite around the recorded position (north up, 800 m wide)\nred + = recorded position")
        ax[2].plot(crop.shape[1] / 2, crop.shape[0] / 2, "r+", ms=18)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        out = os.path.join(args.out, f"debug_site{args.site}_photo{idx}.png")
        fig.savefig(out, dpi=110); plt.close(fig)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
