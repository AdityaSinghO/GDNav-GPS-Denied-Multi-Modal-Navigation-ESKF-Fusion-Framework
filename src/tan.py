"""Terrain Aided Navigation (TAN).

Two estimators are provided:

* `tercom_fix`          batch correlation of a measured terrain-height profile
                        against the DEM (TERCOM-style, mean-removed MAD cost).
                        Used as the measurement source for the ESKF.
* `TerrainParticleFilter` Bayesian alternative that handles multi-modal
                        ambiguity (stand-alone for now; fusing it with the ESKF
                        is a planned extension).

The terrain 'measurement' is baro altitude minus radar-altimeter height above
ground. A constant barometer error shifts the whole profile, so both
estimators remove the profile mean (TERCOM) or fit it per particle (PF).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dem import DEM


@dataclass
class TanFix:
    ok: bool
    reason: str
    position: np.ndarray | None = None   # corrected current position (east, north)
    offset: np.ndarray | None = None     # shift applied to the INS path
    cost: float = float("nan")           # best mean-abs-difference [m]
    cost_second: float = float("nan")    # best cost away from the best cell
    relief: float = float("nan")         # std of the measured profile [m]


def tan_fix_sigma(step: float, dem_res: float) -> float:
    """Heuristic 1-sigma of a TERCOM fix [m] (grid quantisation + DEM resolution).
    To be calibrated against NIS statistics once real data is available."""
    return float(max(2.0 * step, dem_res))


def tercom_fix(dem: DEM, path: np.ndarray, measured: np.ndarray, search_radius: float,
               step: float = 20.0, min_relief: float = 8.0, meas_sigma: float = 7.0,
               max_cost_factor: float = 2.5, uniqueness: float = 0.6,
               exclusion_m: float | None = None) -> TanFix:
    """Find the horizontal shift of `path` that best explains `measured`.

    path      (N,2) positions of the profile samples along the INS path (east, north)
    measured  (N,)  terrain heights measured at those samples
    The returned position is path[-1] + best_offset (the corrected CURRENT position).

    A fix is only declared when
      * the measured profile has enough relief (flat terrain gives no information),
      * the best cost is close to the noise floor, and
      * the best match is clearly better than any match elsewhere (uniqueness).
    """
    path = np.asarray(path, dtype=float)
    m = np.asarray(measured, dtype=float)
    if not np.all(np.isfinite(m)):
        return TanFix(False, "invalid measurements")
    relief = float(m.std())
    if relief < min_relief:
        return TanFix(False, "flat profile", relief=relief)

    offs = np.arange(-search_radius, search_radius + step / 2.0, step)
    OX, OY = np.meshgrid(offs, offs)                       # (ny, nx)
    pe = path[None, None, :, 0] + OX[:, :, None]           # (ny, nx, N)
    pn = path[None, None, :, 1] + OY[:, :, None]
    h = dem.height(pe, pn)
    h = h - h.mean(axis=2, keepdims=True)                  # NaN propagates -> invalid cell
    valid = np.all(np.isfinite(h), axis=2)
    if not valid.any():
        return TanFix(False, "search area outside DEM", relief=relief)
    cost = np.where(valid, np.mean(np.abs(h - (m - m.mean())[None, None, :]), axis=2), np.inf)

    iy, ix = np.unravel_index(np.argmin(cost), cost.shape)
    best = float(cost[iy, ix])
    excl = exclusion_m if exclusion_m is not None else max(10.0 * step, 100.0)
    far = np.hypot(OX - OX[iy, ix], OY - OY[iy, ix]) > excl
    second = float(np.min(np.where(far, cost, np.inf))) if far.any() else float("inf")
    offset = np.array([OX[iy, ix], OY[iy, ix]])

    if best > max_cost_factor * meas_sigma:
        return TanFix(False, "poor match", None, offset, best, second, relief)
    if np.isfinite(second) and best > uniqueness * second:
        return TanFix(False, "ambiguous match", None, offset, best, second, relief)
    return TanFix(True, "ok", path[-1] + offset, offset, best, second, relief)


class TerrainParticleFilter:
    """Particle filter over absolute horizontal position using terrain-height measurements.

    predict(dp)  moves particles by the INS displacement (plus a little process noise)
    update(h)    weights particles by how well DEM height at their position matches h.
    With estimate_bias=True each particle also tracks a running mean residual, which
    approximately absorbs a constant barometer bias (an approximation, documented as such).
    """

    def __init__(self, dem: DEM, center, init_std: float = 200.0, n: int = 3000,
                 meas_sigma: float = 5.0, process_std: float = 0.5,
                 estimate_bias: bool = True, seed: int = 0):
        self.dem = dem
        self.rng = np.random.default_rng(seed)
        self.n = n
        self.x = np.asarray(center, dtype=float)[None, :] + self.rng.normal(0, init_std, (n, 2))
        self.w = np.full(n, 1.0 / n)
        self.meas_sigma = meas_sigma
        self.process_std = process_std
        self.estimate_bias = estimate_bias
        self.res_sum = np.zeros(n)
        self.count = 0

    def predict(self, dp, dt: float = 1.0):
        self.x = self.x + np.asarray(dp, dtype=float)[None, :] \
            + self.rng.normal(0, self.process_std * np.sqrt(dt), self.x.shape)

    def update(self, h_meas: float):
        h_pred = self.dem.height(self.x[:, 0], self.x[:, 1])
        r = h_meas - h_pred
        if self.estimate_bias:
            r = r - (self.res_sum + np.nan_to_num(r)) / (self.count + 1)
            self.res_sum += np.nan_to_num(h_meas - h_pred)
            self.count += 1
        like = np.exp(-0.5 * (r / self.meas_sigma) ** 2)
        like = np.where(np.isfinite(like), like, 0.0)
        w = self.w * like
        s = w.sum()
        if s <= 0 or not np.isfinite(s):
            w = np.full(self.n, 1.0 / self.n)
        else:
            w = w / s
        self.w = w
        if 1.0 / np.sum(w**2) < 0.5 * self.n:
            self._resample()

    def _resample(self):
        positions = (self.rng.random() + np.arange(self.n)) / self.n   # systematic resampling
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), positions), self.n - 1)
        self.x = self.x[idx]
        self.res_sum = self.res_sum[idx]
        self.w = np.full(self.n, 1.0 / self.n)

    def estimate(self):
        mean = np.average(self.x, axis=0, weights=self.w)
        d = self.x - mean
        cov = (d * self.w[:, None]).T @ d
        return mean, cov
