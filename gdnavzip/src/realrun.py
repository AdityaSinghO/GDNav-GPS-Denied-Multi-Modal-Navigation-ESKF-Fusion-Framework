"""INS + SAN + TAN fusion on a REAL UAV-VisLoc flight.

What is real and what is simulated
  real       the flight track (recorded photo positions), the drone photos, the satellite map, the DEM
  simulated  the IMU (accelerometer bias and noise are drawn; nobody recorded one) and the barometer/radar-altimeter
             terrain signal (computed from the DEM along the track)

Truth
  The drone's position in the MAP frame = recorded position + the calibrated map-vs-GPS offset (which turns with the
  flight direction), smoothed with a spline. The kinematic truth is then rebuilt on a fine uniform grid with the exact
  discrete kinematics the filter uses, so a noise-free IMU reproduces it (as in the synthetic tests).

SAN measurement
  fix = ground point at the photo centre (map frame); the drone is above a point displaced from it by the camera tilt,
  so the vehicle position is  fix - tilt  (the filter would take attitude from its own AHRS; the CSV values stand in).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import UnivariateSpline

from .dem import DEM, perturb_dem
from .eskf import HorizontalESKF
from .pipeline import FixEvent, RunResult
from .san import Matcher, SceneLocalizer
from .sim import Truth, simulate_imu, terrain_measurements
from .tan import tan_fix_sigma, tercom_fix
from .degrade import downscale
from .visloc import Site, read_drone_gray
from .visloc_eval import Calibration


def flight_segments(t: np.ndarray, gap_s: float = 20.0, min_photos: int = 30):
    """Index arrays of continuous stretches of the flight (split where photos are > gap_s apart)."""
    d = np.diff(t)
    # a stretch ends at a long gap OR where the clock jumps backwards (found in the real CSVs, e.g. Zhuxi)
    breaks = np.nonzero((d > gap_s) | (d < -0.5))[0] + 1
    return [s for s in np.split(np.arange(len(t)), breaks) if len(s) >= min_photos]


@dataclass
class RealRun:
    site: Site
    calib: Calibration
    photo_idx: np.ndarray       # site indices of the photos in this segment
    photo_step: np.ndarray      # nearest grid step of each photo
    photo_shift: np.ndarray     # grid time minus photo time [s]
    photo_truth: np.ndarray     # (n,2) smoothed true drone position at each photo's own time
    truth: Truth
    a_meas: np.ndarray
    bias_true: np.ndarray
    dem_true: DEM | None
    dem_ref: DEM | None
    terrain_meas: np.ndarray | None
    imu_noise: float
    imu_bias_rw: float
    imu_bias_std: float
    track_dev_m: float          # max gap between the kinematic truth and the smoothed track (sanity check)


def build_real_run(site: Site, calib: Calibration, dem: DEM | None = None, segment: int | None = None,
                   dt: float = 0.5, seed: int = 0, bias_std: float = 0.01, accel_noise_density: float = 0.002,
                   bias_rw_std: float = 2e-5, track_sigma_m: float = 4.0, baro_bias: float = 8.0,
                   terrain_noise: float = 3.0, min_photos: int = 30, gap_s: float = 20.0,
                   max_photos: int | None = None) -> RealRun:
    segs = flight_segments(site.t, gap_s, min_photos)
    if not segs:
        raise ValueError(f"no continuous stretch of >= {min_photos} photos (gaps > {gap_s}s) in this site")
    seg = np.array(max(segs, key=len) if segment is None else segs[segment])
    if max_photos:
        seg = seg[:max_photos]
    t = site.t[seg] - site.t[seg][0]
    keep = [0]                                                       # strictly increasing time: drop repeats
    for q in range(1, len(t)):
        if t[q] - t[keep[-1]] > 0.5:
            keep.append(q)
    seg, t = seg[keep], t[keep]
    hd = np.array([calib.heading_deg(site, i) for i in seg])
    pos = site.pos[seg] + np.array([calib.offset_vector(h) for h in hd])   # drone position, map frame

    s = len(t) * track_sigma_m ** 2
    sp_e = UnivariateSpline(t, pos[:, 0], k=3, s=s)
    sp_n = UnivariateSpline(t, pos[:, 1], k=3, s=s)
    tg = np.arange(0.0, t[-1] + 1e-9, dt)
    p_s = np.stack([sp_e(tg), sp_n(tg)], axis=1)
    v = np.stack([sp_e.derivative()(tg), sp_n.derivative()(tg)], axis=1)
    a = (v[1:] - v[:-1]) / dt
    p = np.zeros_like(p_s)
    p[0] = p_s[0]
    for k in range(len(tg) - 1):                                     # exact discrete kinematics (as the filter uses)
        p[k + 1] = p[k] + v[k] * dt + 0.5 * a[k] * dt * dt
    dev = float(np.max(np.hypot(*(p - p_s).T)))
    heading = np.arctan2(v[:, 0], v[:, 1])
    truth = Truth(tg, p, v, a, heading, dt)

    rng = np.random.default_rng(seed)
    noise_std = accel_noise_density / np.sqrt(dt)
    a_meas, bias = simulate_imu(a, dt, bias_std, noise_std, bias_rw_std, rng)

    step = np.rint(t / dt).astype(int)
    shift = step * dt - t
    photo_truth = np.stack([sp_e(t), sp_n(t)], axis=1)
    dem_ref = perturb_dem(dem, seed=seed + 12) if dem is not None else None
    tmeas = terrain_measurements(dem, p, terrain_noise, baro_bias, rng) if dem is not None else None
    return RealRun(site, calib, seg, step, shift, photo_truth, truth, a_meas, bias, dem, dem_ref, tmeas,
                   noise_std, bias_rw_std, bias_std, dev)


@dataclass
class RealFusionConfig:
    san_sigma_m: float = 8.0          # assumed 1-sigma of a SAN fix (measured on real data: median ~5 m, p90 ~13 m)
    san_jump_m: float = 40.0          # a fix this far from the filter's estimate is a 'big correction' ...
    san_jump_min_inliers: int = 40    # ... and then needs this many RANSAC inliers (real fixes: typically 40-190)
    san_every: int = 1                # use every n-th photo
    san_min_radius: float = 60.0
    san_max_radius: float = 300.0
    reduce: int = 4
    photo_downscale: float = 1.0      # shrink photos before matching (a low-passed photo matches the satellite map better)
    min_inliers: int = 15
    max_rot_deg: float = 25.0
    tan_stride_s: float = 1.0
    tan_period_s: float = 30.0
    tan_window_s: float = 60.0
    tan_step: float = 20.0
    tan_max_radius: float = 1500.0
    tan_meas_sigma: float = 7.0
    tan_uniqueness: float = 0.6
    init_pos_std: float = 5.0
    wrong_fix_m: float = 60.0


def run_real_fusion(rr: RealRun, use_tan: bool = False, use_san: bool = False, cfg: RealFusionConfig | None = None,
                    matcher: Matcher | None = None, seed: int = 0, label: str = "",
                    frame_cache: dict | None = None, progress=None) -> RunResult:
    cfg = cfg or RealFusionConfig()
    if use_tan and rr.dem_ref is None:
        raise ValueError("TAN needs a DEM: build the run with dem=...")
    rng = np.random.default_rng(seed)
    tr, site, calib = rr.truth, rr.site, rr.calib
    dt, N = tr.dt, tr.p.shape[0]
    kf = HorizontalESKF(tr.p[0] + rng.normal(0, cfg.init_pos_std, 2), tr.v[0], pos_std=cfg.init_pos_std, vel_std=0.1,
                        bias_std=1.5 * rr.imu_bias_std, accel_noise_std=rr.imu_noise, bias_rw_std=rr.imu_bias_rw)
    loc = SceneLocalizer(site.ref, matcher, min_inliers=cfg.min_inliers, max_scale_dev=0.2,
                         max_rot_deg=cfg.max_rot_deg) if use_san else None
    frames = frame_cache if frame_cache is not None else {}
    photo_at = {}
    for n, st in enumerate(rr.photo_step):
        photo_at.setdefault(int(st), []).append(n)
    agl = site.agl()
    stride = max(1, int(round(cfg.tan_stride_s / dt)))
    period = max(1, int(round(cfg.tan_period_s / dt)))
    W = max(2, int(round(cfg.tan_window_s / cfg.tan_stride_s)))

    csum = np.zeros((N, 2))
    est = np.zeros((N, 2))
    est[0] = kf.p
    events: list[FixEvent] = []
    for k in range(N - 1):
        csum[k + 1] = csum[k] + kf.predict(rr.a_meas[k], dt)
        j = k + 1

        if use_san:
            for n in photo_at.get(j, []):
                if n % cfg.san_every:
                    continue
                i = int(rr.photo_idx[n])
                if i not in frames:
                    frames[i] = read_drone_gray(site.paths[i], cfg.reduce)
                hd = calib.heading_deg(site, i)
                tl = site.tilt_disp(i, hd)
                f = max(1.0, cfg.photo_downscale)
                g = calib.k_gsd * agl[i] * cfg.reduce * f
                radius = float(np.clip(3 * kf.pos_sigma() + 30, cfg.san_min_radius, cfg.san_max_radius))
                fix = loc.localize(downscale(frames[i], f), g, np.radians(hd), kf.p + tl, radius)
                if fix is None:
                    events.append(FixEvent(j, "SAN", False, loc.last_reason))
                else:
                    veh = fix.position - tl                              # vehicle position at the photo's time
                    err = float(np.hypot(*(veh - rr.photo_truth[n])))
                    innov = float(np.hypot(*(veh - kf.p)))
                    if innov > cfg.san_jump_m and fix.n_inliers < cfg.san_jump_min_inliers:
                        # a big correction backed by few inliers is how a false match gets in: refuse it
                        events.append(FixEvent(j, "SAN", False, "big jump, few inliers", err, float("nan"),
                                               fix.n_inliers, innov))
                    else:
                        acc, nis = kf.update_position(veh + kf.v * rr.photo_shift[n], cfg.san_sigma_m ** 2)
                        events.append(FixEvent(j, "SAN", acc, "ok" if acc else "gated", err, nis,
                                               fix.n_inliers, innov))
                if progress:
                    progress(j, N)

        if use_tan and j % period == 0 and j - stride * (W - 1) >= 0:
            idx = j - stride * np.arange(W - 1, -1, -1)
            path = kf.p - (csum[j] - csum[idx])
            radius = float(np.clip(3 * kf.pos_sigma() + 2 * cfg.tan_step, 80.0, cfg.tan_max_radius))
            fix = tercom_fix(rr.dem_ref, path, rr.terrain_meas[idx], radius, cfg.tan_step,
                             meas_sigma=cfg.tan_meas_sigma, uniqueness=cfg.tan_uniqueness)
            if not fix.ok:
                events.append(FixEvent(j, "TAN", False, fix.reason))
            else:
                err = float(np.hypot(*(fix.position - tr.p[j])))
                acc, nis = kf.update_position(fix.position, tan_fix_sigma(cfg.tan_step, rr.dem_ref.res) ** 2)
                events.append(FixEvent(j, "TAN", acc, "ok" if acc else "gated", err, nis))
        est[j] = kf.p
    return RunResult(label, est, tr.p, events)
