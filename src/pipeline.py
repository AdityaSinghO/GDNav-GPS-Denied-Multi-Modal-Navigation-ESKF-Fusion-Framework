"""End-to-end run of the navigation filter on a `World`, plus evaluation metrics.

run_fusion(world, use_tan, use_san) -> RunResult
    A: INS only        (use_tan=False, use_san=False)
    B: INS + TAN       (use_tan=True)
    C: INS + SAN       (use_san=True)
    D: INS + SAN + TAN (both)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .eskf import HorizontalESKF
from .san import Matcher, SceneLocalizer
from .synth import render_frame
from .tan import tan_fix_sigma, tercom_fix
from .world import World


@dataclass
class FusionConfig:
    san_period: int = 10          # steps (= seconds at dt=1) between camera fixes
    tan_period: int = 30
    tan_window: int = 60          # samples in a terrain profile
    tan_step: float = 20.0        # TERCOM search grid step [m]
    tan_meas_sigma: float = 7.0   # profile mismatch floor: sensor noise + onboard-DEM error [m]
    tan_uniqueness: float = 0.6   # best cost must be < this x the best cost elsewhere (lower = stricter)
    min_radius: float = 80.0
    max_radius: float = 1500.0
    heading_noise_deg: float = 1.0
    alt_noise_frac: float = 0.01
    init_pos_std: float = 5.0
    frame_noise_std: float = 4.0
    frame_blur_sigma: float = 1.0
    wrong_fix_m: float = 100.0    # an ACCEPTED fix this far from truth counts as a wrong fix


@dataclass
class FixEvent:
    k: int
    kind: str                     # 'SAN' or 'TAN'
    accepted: bool
    reason: str
    err_m: float = float("nan")   # fix error vs truth (nan if no fix produced)
    nis: float = float("nan")
    n_inliers: int = 0            # SAN: RANSAC inliers behind the fix
    innov_m: float = float("nan")  # distance between the fix and the filter's own estimate when it arrived


@dataclass
class RunResult:
    label: str
    est_p: np.ndarray
    truth_p: np.ndarray
    events: list = field(default_factory=list)


def run_fusion(world: World, use_tan: bool = False, use_san: bool = False,
               cfg: FusionConfig | None = None, matcher: Matcher | None = None,
               seed: int = 0, label: str = "") -> RunResult:
    cfg = cfg or FusionConfig()
    rng = np.random.default_rng(seed)
    tr = world.truth
    dt = tr.dt
    N = tr.p.shape[0]

    kf = HorizontalESKF(tr.p[0] + rng.normal(0, cfg.init_pos_std, 2), tr.v[0],
                        pos_std=cfg.init_pos_std, vel_std=0.1, bias_std=1.5 * world.imu_bias_std,
                        accel_noise_std=world.imu_noise, bias_rw_std=world.imu_bias_rw)
    localizer = SceneLocalizer(world.ref_map, matcher) if use_san else None

    csum = np.zeros((N, 2))       # cumulative PREDICTED displacement (ignores fix jumps)
    est = np.zeros((N, 2))
    est[0] = kf.p
    events: list[FixEvent] = []

    for k in range(N - 1):
        csum[k + 1] = csum[k] + kf.predict(world.a_meas[k], dt)
        j = k + 1
        true_p = tr.p[j]

        if use_san and j % cfg.san_period == 0:
            agl = world.alt_msl - float(world.dem_true.height(*true_p))
            gsd_true = world.camera.gsd(agl)
            frame = render_frame(world.seen_map, true_p[0], true_p[1], tr.heading[j], gsd_true,
                                 world.camera.size, cfg.frame_noise_std, cfg.frame_blur_sigma, rng)
            hd_est = tr.heading[j] + np.radians(rng.normal(0, cfg.heading_noise_deg))
            gsd_est = gsd_true * (1 + rng.normal(0, cfg.alt_noise_frac))
            radius = float(np.clip(3 * kf.pos_sigma() + 30, cfg.min_radius, cfg.max_radius))
            fix = localizer.localize(frame, gsd_est, hd_est, kf.p, radius)
            if fix is None:
                events.append(FixEvent(j, "SAN", False, localizer.last_reason))
            else:
                err = float(np.hypot(*(fix.position - true_p)))
                acc, nis = kf.update_position(fix.position, fix.sigma ** 2)
                events.append(FixEvent(j, "SAN", acc, "ok" if acc else "gated", err, nis))

        if use_tan and j % cfg.tan_period == 0 and j >= cfg.tan_window:
            i0 = j - cfg.tan_window + 1
            path = kf.p - (csum[j] - csum[i0:j + 1])
            radius = float(np.clip(3 * kf.pos_sigma() + 2 * cfg.tan_step, cfg.min_radius, cfg.max_radius))
            fix = tercom_fix(world.dem_ref, path, world.terrain_meas[i0:j + 1], radius, cfg.tan_step,
                              meas_sigma=cfg.tan_meas_sigma, uniqueness=cfg.tan_uniqueness)
            if not fix.ok:
                events.append(FixEvent(j, "TAN", False, fix.reason))
            else:
                err = float(np.hypot(*(fix.position - true_p)))
                sigma = tan_fix_sigma(cfg.tan_step, world.dem_ref.res)
                acc, nis = kf.update_position(fix.position, sigma ** 2)
                events.append(FixEvent(j, "TAN", acc, "ok" if acc else "gated", err, nis))

        est[j] = kf.p

    return RunResult(label, est, tr.p, events)


# ------------------------------------------------------------------------ metrics
def summarise(res: RunResult, skip: int = 60, wrong_fix_m: float = 100.0) -> dict:
    """Error statistics after the first `skip` seconds, plus fix bookkeeping."""
    err = np.hypot(*(res.est_p - res.truth_p).T)[skip:]
    out = {
        "label": res.label,
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "cep50_m": float(np.percentile(err, 50)),
        "cep95_m": float(np.percentile(err, 95)),
        "max_m": float(err.max()),
        "final_m": float(err[-1]),
    }
    for kind in ("SAN", "TAN"):
        ev = [e for e in res.events if e.kind == kind]
        acc = [e for e in ev if e.accepted]
        out[f"{kind}_tried"] = len(ev)
        out[f"{kind}_accepted"] = len(acc)
        out[f"{kind}_wrong"] = sum(1 for e in acc if e.err_m > wrong_fix_m)
        errs = [e.err_m for e in acc if np.isfinite(e.err_m)]
        out[f"{kind}_med_err"] = float(np.median(errs)) if errs else float("nan")
    return out


def drift_vs_distance(est_p: np.ndarray, truth_p: np.ndarray):
    """(distance travelled [m], position error [m]) - for plotting drift growth."""
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(truth_p, axis=0).T))])
    return dist, np.hypot(*(est_p - truth_p).T)


def cep(errors: np.ndarray, p: float = 50.0) -> float:
    return float(np.percentile(errors, p))
