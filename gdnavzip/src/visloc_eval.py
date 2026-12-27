"""SAN evaluation on real UAV-VisLoc photos.

Three things in the dataset are NOT documented, so they are measured from the data:
  1. the ground sampling distance (GSD) of the drone photos (camera intrinsics are not given),
     expressed as `k_gsd` = full-resolution metres-per-pixel per metre of height above ground;
  2. the yaw convention (which of Phi1/Phi2/track-course, with what sign and offset, gives the
     direction in which the image 'up' axis points, clockwise from north);
  3. a constant offset between the photo's recorded GPS position and where the photo lands on the
     satellite map (map registration + GPS error). Real data showed ~25-30 m.

All come out of matching a few photos at known positions. Matchers that are rotation invariant (SIFT)
need no heading for this; learned matchers (LightGlue) are given the CSV yaw values as heading hypotheses.

Then `evaluate_san` localises many photos from a deliberately wrong position prior and compares every
fix with the photo's recorded position, before and after removing the constant offset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .san import Matcher, OpenCVMatcher, SceneLocalizer
from .degrade import downscale
from .visloc import Site, read_drone_gray

# full-res GSD per metre of height above ground; spans roughly 0.001 m ... 2.0 m per pixel at 400 m
DEFAULT_K_GRID = tuple(float(x) for x in np.geomspace(1e-5, 2.0e-3, 9))


def make_matcher(name: str = "sift", keypoints: int = 4096, device: str | None = None):
    if name == "sift":
        return OpenCVMatcher()
    if name == "lightglue":
        from .san import LightGlueMatcher
        return LightGlueMatcher(max_keypoints=keypoints, device=device)
    raise ValueError(f"unknown matcher {name!r} (use 'sift' or 'lightglue')")


def wrap180(x):
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def circ_center(d_deg):
    """Circular mean then median of the residuals around it -> (center_deg, spread_deg)."""
    d = np.asarray(d_deg, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan"), float("inf")
    c0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(d)))))
    r = wrap180(d - c0)
    return float(wrap180(c0 + np.median(r))), float(np.median(np.abs(r - np.median(r))) * 1.4826)


@dataclass
class Calibration:
    k_gsd: float
    yaw_source: str      # 'phi1' | 'phi2' | 'course'
    sign: int            # +1 / -1
    offset_deg: float
    spread_deg: float    # robust std of (measured yaw - calibrated yaw); small = convention found
    n_used: int
    log: str = ""
    offset_en: tuple = (0.0, 0.0)   # (east, north) metres: fix position minus recorded position
    offset_spread_m: float = 0.0    # robust spread of that offset across photos
    tilt: bool = True               # camera-tilt displacement removed before measuring the offset
    offset_fr: tuple = (0.0, 0.0)   # the same offset in the PHOTO frame: (forward, right) metres
    offset_frame: str = "world"     # which of the two models fits better: 'world' or 'photo'
    agl_mode: str = "dem"           # how height above ground was obtained when this was calibrated (must match at use)

    def offset_vector(self, heading_deg: float) -> np.ndarray:
        """East/north offset for a photo flying with this heading."""
        if self.offset_frame == "world":
            return np.array(self.offset_en, dtype=float)
        psi = np.radians(heading_deg)
        f0, r0 = self.offset_fr
        return np.array([f0 * np.sin(psi) + r0 * np.cos(psi), f0 * np.cos(psi) - r0 * np.sin(psi)])

    def describe_offset(self) -> str:
        if self.offset_frame == "photo":
            return (f"in the photo frame: forward {self.offset_fr[0]:+.1f} m, right {self.offset_fr[1]:+.1f} m "
                    f"(spread {self.offset_spread_m:.1f} m)  [it turns with the flight direction]")
        return (f"in the map frame: east {self.offset_en[0]:+.1f} m, north {self.offset_en[1]:+.1f} m "
                f"(spread {self.offset_spread_m:.1f} m)")

    def heading_deg(self, site: Site, i: int) -> float:
        col = {"phi1": site.phi1, "phi2": site.phi2, "course": site.course}[self.yaw_source]
        v = col[i] if np.isfinite(col[i]) else site.course[i]     # fall back to the track direction
        return float((self.sign * v + self.offset_deg) % 360.0)


def _spread_idx(n_total: int, n: int):
    return np.unique(np.linspace(0, n_total - 1, n).round().astype(int))


def texture_score(img: np.ndarray) -> float:
    """How much detail a photo has (variance of the Laplacian). Open water / haze scores ~0."""
    import cv2
    return float(cv2.Laplacian(img, cv2.CV_32F).var())


def textured_idx(site: Site, n: int, pool_factor: int = 4, candidates=None):
    """n photos spread along the flight, taking the most textured one from each stretch, so calibration is not
    wasted on open water or blank fields (those photos cannot match, and that is not a calibration problem)."""
    candidate_idx = np.arange(len(site)) if candidates is None else np.unique(np.asarray(candidates, dtype=int))
    candidate_idx = candidate_idx[(candidate_idx >= 0) & (candidate_idx < len(site))]
    if not candidate_idx.size or n <= 0:
        return np.array([], dtype=int)
    n = min(int(n), len(candidate_idx))
    pool_pos = _spread_idx(len(candidate_idx), min(len(candidate_idx), n * pool_factor))
    pool = candidate_idx[pool_pos]
    scores = {int(i): texture_score(read_drone_gray(site.paths[int(i)], 8)) for i in pool}
    chosen = [max(map(int, part), key=lambda i: scores[i]) for part in np.array_split(pool, n) if len(part)]
    floor = 0.25 * float(np.median(list(scores.values())))          # a stretch that is all blank contributes nothing
    kept = [i for i in chosen if scores[i] >= floor] or [max(scores, key=scores.get)]
    return np.array(sorted(set(kept)))


def _csv_headings(site: Site, i: int):
    """Heading hypotheses taken from the CSV (Phi2, Phi1, track course), de-duplicated."""
    out = []
    for v in (site.phi2[i], site.phi1[i], site.course[i]):
        if np.isfinite(v) and all(abs(float(wrap180(v - u))) > 4.0 for u in out):
            out.append(float(v))
    return out


def calibrate(site: Site, matcher: Matcher | None = None, n_frames: int = 12, reduce: int = 4,
              k_grid=DEFAULT_K_GRID, prior_std: float = 40.0, radius: float = 250.0,
              seed: int = 0, verbose: bool = True, rotation_steps: int = 12,
              hypotheses: str = "grid", accept_m: float = 80.0, textured: bool = True,
              min_matched: int = 3, tilt: bool = True, frame_indices=None) -> Calibration:
    """Measure photo GSD, yaw convention and the constant map-vs-GPS offset.

    hypotheses="grid": rotation_steps evenly spaced headings (12 = try 12 headings evenly spaced).
    hypotheses="csv" : try the CSV's own yaw values (Phi2, Phi1, course) as headings - far fewer matcher
                       calls, suited to LightGlue (tolerates ~+-25 deg residual rotation).
    accept_m: a fix counts as 'on the right spot' if within this distance of the recorded position
              (must exceed the map-vs-GPS offset)."""
    rng = np.random.default_rng(seed)
    matcher = matcher or OpenCVMatcher()
    if frame_indices is not None:
        idx = np.unique(np.asarray(frame_indices, dtype=int))
        idx = idx[(idx >= 0) & (idx < len(site))]
    else:
        idx = textured_idx(site, n_frames) if textured else _spread_idx(len(site), n_frames)
    if not len(idx):
        raise RuntimeError("Calibration failed: no calibration photos were selected")
    if verbose:
        print(f"   calibrating on photos {[int(i) for i in idx]}")
    frames = {int(i): read_drone_gray(site.paths[i], reduce) for i in idx}
    priors = {int(i): site.pos[i] + rng.normal(0, prior_std, 2) for i in idx}
    if hypotheses == "csv":
        max_rot = 40.0
        hyps_for = lambda i: _csv_headings(site, i)  # noqa: E731
    else:
        max_rot = 15.0  # allow up to ±15 deg residual rotation after affine fit
        step = 360.0 / max(1, rotation_steps)
        grid = [int(round(h)) for h in np.arange(0, 360, step)]
        hyps_for = lambda i: grid  # noqa: E731
    loc = SceneLocalizer(site.ref, matcher, min_inliers=12, max_scale_dev=5.0, max_rot_deg=max_rot)

    log = []
    best = None
    for k in k_grid:
        valid, reasons, errs = [], {}, []
        for i in idx:
            i = int(i)
            g = k * site.agl()[i] * reduce
            best_fix = None
            for h in hyps_for(i):
                fix = loc.localize(frames[i], g, np.radians(h), priors[i], radius)
                if fix is None:
                    key = loc.last_reason.split(" (")[0]
                    reasons[key] = reasons.get(key, 0) + 1
                    continue
                tl = site.tilt_disp(i, h + fix.rotation_deg) if tilt else 0.0
                dvec = fix.position - tl - site.pos[i]
                err = float(np.hypot(*dvec))
                errs.append(err)
                if err < accept_m and (best_fix is None or fix.n_inliers > best_fix[3]):
                    best_fix = (i, fix.scale, float(wrap180(h + fix.rotation_deg)), fix.n_inliers, dvec)
            if best_fix is not None:
                valid.append(best_fix)
        extra = ""
        if not valid:
            extra = (f"; no-fix reasons {reasons}" if reasons else "") + \
                    (f"; {len(errs)} fixes returned but all wrong (median error {np.median(errs):.0f} m)" if errs else "")
        line = f"k={k:.2e} (photo GSD at 400 m: {k * 400:.3f} m/px): {len(valid)}/{len(idx)} matched{extra}"
        log.append(line)
        if verbose:
            print("  ", line)
        score = (len(valid), sum(v[3] for v in valid))
        if best is None or score > best[0]:
            best = (score, k, valid)
    (n_ok, _), k_best, valid = best
    if n_ok < min_matched:
        raise RuntimeError(f"Calibration failed: fewer than {min_matched} photos matched at any GSD guess.\n"
                           + "\n".join(log) + "\nTry --reduce 2, a different --map-gsd, --matcher lightglue, or another site.")

    # constant map-vs-GPS offset. Two models: fixed in the MAP frame (east/north) or fixed in the PHOTO frame
    # (forward/right - e.g. GPS time lag x speed or a mounting offset, which turns with the flight direction).
    # Keep whichever leaves the smaller scatter across photos.
    dv = np.array([v[4] for v in valid])
    psi_v = np.radians([v[2] for v in valid])
    fvec = np.stack([np.sin(psi_v), np.cos(psi_v)], axis=1)
    rvec = np.stack([np.cos(psi_v), -np.sin(psi_v)], axis=1)
    fr = np.stack([(dv * fvec).sum(1), (dv * rvec).sum(1)], axis=1)
    off_w = np.median(dv, axis=0)
    off_p = np.median(fr, axis=0)
    res_w = np.hypot(*(dv - off_w).T)
    res_p = np.hypot(*(fr - off_p).T)
    use_photo = bool(np.median(res_p) < 0.9 * np.median(res_w))
    keep = (res_p if use_photo else res_w) < 20.0
    if keep.sum() < min_matched:
        raise RuntimeError("Calibration failed: the matched photos disagree with each other about the map-vs-GPS "
                           f"offset ({np.round(dv).tolist()} m), so they are probably false matches.\n" + "\n".join(log))
    valid = [v for v, kp in zip(valid, keep) if kp]
    dv, fr = dv[keep], fr[keep]
    off_w, off_p = np.median(dv, axis=0), np.median(fr, axis=0)
    off_spread = float(np.median(np.hypot(*(fr - off_p).T))) if use_photo else float(np.median(np.hypot(*(dv - off_w).T)))
    off = off_w

    k_ref = float(k_best * np.median([v[1] for v in valid]))        # g_true = g_guess * scale
    psi = np.array([v[2] for v in valid])           # fitted heading (deg, clockwise from north)
    ids = np.array([v[0] for v in valid])
    cands = []
    for name, col in (("phi1", site.phi1), ("phi2", site.phi2), ("course", site.course)):
        if not np.isfinite(col[ids]).any():
            continue                                  # this site has no such column (e.g. 07 has no yaw)
        for sign in (+1, -1):
            o, spread = circ_center(psi - sign * col[ids])
            cands.append((spread + (0.0 if sign == 1 else 5.0), name, sign, o))   # prior: yaw columns are clockwise-positive
    cands.sort()
    spread, name, sign, o = cands[0]
    if verbose:
        print(f"  best GSD guess k={k_best:.2e}, refined k={k_ref:.3e} "
              f"(full-res GSD at 400 m above ground = {k_ref * 400:.3f} m/px)")
        print(f"  map-vs-recorded-GPS offset {Calibration(0, '', 1, 0, 0, 0, offset_en=(float(off_w[0]), float(off_w[1])), offset_spread_m=off_spread, offset_fr=(float(off_p[0]), float(off_p[1])), offset_frame='photo' if use_photo else 'world').describe_offset()}")
        print(f"     (scatter if modelled in the map frame {np.median(res_w):.1f} m, in the photo frame {np.median(res_p):.1f} m)")
        for c in cands[:3]:
            print(f"   yaw candidate {c[1]:6s} sign {c[2]:+d}: offset {c[3]:7.1f} deg, spread {c[0]:5.1f} deg")
    return Calibration(k_ref, name, sign, o % 360.0, spread, len(valid), "\n".join(log),
                       (float(off[0]), float(off[1])), off_spread, tilt,
                       (float(off_p[0]), float(off_p[1])), "photo" if use_photo else "world", site.agl_mode)


def evaluate_san(site: Site, calib: Calibration, matcher: Matcher | None = None, n_frames: int = 40,
                 reduce: int = 4, prior_std: float = 100.0, radius: float = 400.0, seed: int = 1,
                 max_rot_deg: float = 25.0, max_scale_dev: float = 0.5, min_inliers: int = 15, verbose: bool = True,
                 apply_offset: bool = True, photo_downscale: float = 1.0, frame_indices=None):
    """Localise `n_frames` photos starting from a wrong prior; return per-photo records.

    err     = fix error vs the recorded position AFTER removing camera-tilt displacement and the calibrated
              constant offset
    raw_err = fix error vs the recorded position as-is"""
    rng = np.random.default_rng(seed)
    matcher = matcher or OpenCVMatcher()
    loc = SceneLocalizer(site.ref, matcher, min_inliers=min_inliers, max_scale_dev=max_scale_dev, max_rot_deg=max_rot_deg)
    records = []
    indices = _spread_idx(len(site), n_frames) if frame_indices is None else np.unique(np.asarray(frame_indices, dtype=int))
    indices = indices[(indices >= 0) & (indices < len(site))]
    for i in indices:
        i = int(i)
        frame = read_drone_gray(site.paths[i], reduce)
        if photo_downscale > 1.0:           # a low-passed photo matches the (blurrier) satellite map better
            frame = downscale(frame, photo_downscale)
        hd_deg = calib.heading_deg(site, i)
        off = calib.offset_vector(hd_deg) if apply_offset else np.zeros(2)
        prior = site.pos[i] + off + rng.normal(0, prior_std, 2)
        g = calib.k_gsd * site.agl()[i] * reduce * max(1.0, photo_downscale)
        hd = np.radians(hd_deg)
        fix = loc.localize(frame, g, hd, prior, radius)
        rec = dict(i=i, true=site.pos[i], prior_err=float(np.hypot(*(prior - off - site.pos[i]))), ok=fix is not None,
                   reason=loc.last_reason)
        if fix is not None:
            tl = site.tilt_disp(i, calib.heading_deg(site, i)) if calib.tilt else np.zeros(2)
            rec.update(err=float(np.hypot(*(fix.position - tl - off - site.pos[i]))),
                       raw_err=float(np.hypot(*(fix.position - site.pos[i]))),
                       d=fix.position - site.pos[i], heading=calib.heading_deg(site, i), tilt=tl,
                       inliers=fix.n_inliers, scale=fix.scale, rot=fix.rotation_deg, sigma=fix.sigma)
        records.append(rec)
        if verbose:
            tail = (f"err {rec['err']:6.1f} m (raw {rec['raw_err']:5.1f}), {rec['inliers']:3d} inliers"
                    if rec["ok"] else f"no fix ({rec['reason']})")
            print(f"   photo {i:4d}: prior off by {rec['prior_err']:6.1f} m -> {tail}")
    return records


def summarise_records(records, wrong_m: float = 60.0) -> dict:
    ok = [r for r in records if r["ok"]]
    candidates = [r for r in records if r.get("raw_ok", r["ok"])]
    errs = np.array([r["err"] for r in ok]) if ok else np.array([np.nan])
    raws = np.array([r["raw_err"] for r in ok]) if ok else np.array([np.nan])
    candidate_errs = np.array([r["err"] for r in candidates if "err" in r], dtype=float)
    return {
        "photos": len(records),
        "candidate_fixes": len(candidates),
        "candidate_wrong_fixes": int(np.sum(candidate_errs > wrong_m)),
        "ambiguous_fixes": sum(bool(r.get("ambiguous")) for r in records),
        "temporal_rejections": sum(bool(r.get("temporal_rejected")) for r in records),
        "fixes": len(ok),
        "success_rate": len(ok) / max(1, len(records)),
        "median_err_m": float(np.median(errs)),
        "p90_err_m": float(np.percentile(errs, 90)) if ok else float("nan"),
        "max_err_m": float(np.max(errs)),
        "median_raw_err_m": float(np.median(raws)),
        "wrong_fixes": int(np.sum(errs > wrong_m)) if ok else 0,
        "median_prior_err_m": float(np.median([r["prior_err"] for r in records])),
    }


def tilt_analysis(site: Site, records) -> dict | None:
    """Is the map-vs-GPS discrepancy explained by camera tilt?

    If the recorded lat/lon is the DRONE's position rather than the ground point at the photo centre, the
    centre is displaced by about  height x tan(tilt)  in the direction the camera leans. We rotate each fix
    discrepancy d = fix - recorded into the photo frame (forward / right) and correlate it with
    height*tan(pitch) and height*tan(roll). A slope near +-1 with a high correlation means 'yes'.
    """
    ok = [r for r in records if r["ok"] and "d" in r]
    if len(ok) < 5 or site.pitch is None or not np.isfinite(site.pitch).any():
        return None
    h = np.array([site.agl()[r["i"]] for r in ok])
    psi = np.radians([r["heading"] for r in ok])
    d = np.array([r["d"] for r in ok])
    fwd = d[:, 0] * np.sin(psi) + d[:, 1] * np.cos(psi)
    right = d[:, 0] * np.cos(psi) - d[:, 1] * np.sin(psi)
    tp = h * np.tan(np.radians([site.pitch[r["i"]] for r in ok]))
    tr = h * np.tan(np.radians([site.roll[r["i"]] for r in ok]))
    out = {"n": len(ok)}
    for name, a in (("forward", fwd), ("right", right)):
        for tname, t in (("pitch", tp), ("roll", tr)):
            if np.std(a) > 1e-9 and np.std(t) > 1e-9:
                out[f"{name}~{tname}"] = (float(np.corrcoef(a, t)[0, 1]), float(np.polyfit(t, a, 1)[0]))
    if all("tilt" in r for r in ok):
        res = d - np.array([r["tilt"] for r in ok])             # what is left after removing the tilt model
        out["resid_forward_std_m"] = float((res[:, 0] * np.sin(psi) + res[:, 1] * np.cos(psi)).std())
        out["resid_right_std_m"] = float((res[:, 0] * np.cos(psi) - res[:, 1] * np.sin(psi)).std())
    out["mean_forward_m"], out["mean_right_m"] = float(fwd.mean()), float(right.mean())
    out["std_forward_m"], out["std_right_m"] = float(fwd.std()), float(right.std())
    return out


def calibration_to_json(cal: Calibration, path: str) -> None:
    import dataclasses
    import json
    d = dataclasses.asdict(cal)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def calibration_from_json(path: str) -> Calibration:
    import json
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    d["offset_en"] = tuple(d["offset_en"])
    d["offset_fr"] = tuple(d["offset_fr"])
    return Calibration(**d)
