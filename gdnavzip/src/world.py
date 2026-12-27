"""A complete synthetic test world: terrain, imagery, flight path and sensor data.

Design choices that keep the test honest:
 * the drone's sensors see the TRUE terrain and a DIFFERENT-DATE copy of the imagery,
   while the onboard maps are perturbed / older versions (no 'inverse crime');
 * terrain is flat in the west (TAN has nothing to match) and imagery is featureless in
   the east (SAN has nothing to match), so the two sensors are complementary by construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .dem import DEM, perturb_dem, synthetic_dem
from .san import ReferenceMap
from .sim import Truth, fly_waypoints, simulate_imu, terrain_measurements
from .synth import appearance_variant, synthetic_satellite_map


@dataclass
class CameraModel:
    fov_deg: float = 60.0
    size: tuple = (640, 480)

    def gsd(self, agl: float) -> float:
        """Metres per pixel on the ground for a nadir camera at height `agl`."""
        return 2.0 * agl * np.tan(np.radians(self.fov_deg) / 2.0) / self.size[0]


@dataclass
class World:
    truth: Truth
    dem_true: DEM            # what the terrain sensor measures
    dem_ref: DEM             # onboard (imperfect) DEM used for matching
    ref_map: ReferenceMap    # onboard satellite map
    seen_map: ReferenceMap   # what the drone camera actually sees (different date)
    a_meas: np.ndarray       # (N-1,2) IMU
    bias_true: np.ndarray    # (N-1,2)
    terrain_meas: np.ndarray  # (N,)
    camera: CameraModel
    alt_msl: float
    imu_noise: float
    imu_bias_rw: float
    imu_bias_std: float = 0.01


def _flatten_region(img: np.ndarray, col0: int) -> np.ndarray:
    """Make the imagery east of col0 almost featureless (like sand, snow or water)."""
    out = img.copy().astype(np.float32)
    region = cv2.GaussianBlur(out[:, col0:], (0, 0), 30)
    mean = region.mean()
    out[:, col0:] = mean + 0.12 * (region - mean)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_world(seed: int = 0, size_m: float = 6000.0, map_gsd: float = 2.0, dem_res: float = 20.0,
                duration: float = 900.0, speed: float = 25.0, relief_m: float = 60.0,
                flat_west_fraction: float = 0.35, featureless_east_fraction: float = 0.30,
                alt_msl: float = 1250.0, bias_std: float = 0.01, accel_noise_std: float = 0.002,
                bias_rw_std: float = 2e-5, baro_bias: float = 8.0, terrain_noise: float = 3.0,
                waypoints=None) -> World:
    rng = np.random.default_rng(seed)
    margin = 0.12 * size_m
    if waypoints is None:
        lo, hi = margin, size_m - margin
        ys = np.arange(margin, size_m - margin + 1, 0.18 * size_m)
        waypoints = []
        for i, y in enumerate(ys):
            xs = (lo, hi) if i % 2 == 0 else (hi, lo)
            waypoints += [(xs[0], y), (xs[1], y)]
    truth = fly_waypoints(waypoints, speed=speed, duration=duration)
    a_meas, bias = simulate_imu(truth.a, truth.dt, bias_std, accel_noise_std, bias_rw_std, rng)

    dem_true = synthetic_dem(size_m, dem_res, relief_m=relief_m, flat_west_fraction=flat_west_fraction,
                             seed=seed + 11)
    dem_ref = perturb_dem(dem_true, seed=seed + 12)
    tmeas = terrain_measurements(dem_true, truth.p, terrain_noise, baro_bias, rng)

    size_px = int(round(size_m / map_gsd))
    base = synthetic_satellite_map(size_px, seed=seed + 21)
    base = _flatten_region(base, int((1.0 - featureless_east_fraction) * size_px))
    ref = ReferenceMap(base, 0.0, size_m, map_gsd)
    seen = ReferenceMap(appearance_variant(base, seed=seed + 22), 0.0, size_m, map_gsd)
    return World(truth, dem_true, dem_ref, ref, seen, a_meas, bias, tmeas, CameraModel(),
                 alt_msl, accel_noise_std, bias_rw_std, bias_std)
