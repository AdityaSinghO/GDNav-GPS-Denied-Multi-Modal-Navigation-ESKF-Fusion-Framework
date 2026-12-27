"""Simulation of the vehicle, its IMU, and its terrain-height sensor.

Navigation-level horizontal model (position/velocity in local ENU, 2D).
The discrete kinematics used here are EXACTLY the ones used by the filter's
prediction step, so a noise-free IMU reproduces the truth to machine precision
(this is a unit test). A full 6-DoF strapdown model with quaternion attitude
(Sola, arXiv:1711.02508) is the planned next step; see README.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dem import DEM


@dataclass
class Truth:
    t: np.ndarray        # (N,) seconds
    p: np.ndarray        # (N,2) east, north [m]
    v: np.ndarray        # (N,2) [m/s]
    a: np.ndarray        # (N-1,2) acceleration applied over step k -> k+1 [m/s^2]
    heading: np.ndarray  # (N,) course, radians clockwise from north
    dt: float


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def fly_waypoints(waypoints, speed: float = 25.0, dt: float = 1.0, duration: float = 800.0,
                  max_turn_rate_deg: float = 3.0, switch_radius: float = 400.0) -> Truth:
    """Constant-speed flight through waypoints with a turn-rate limit."""
    wps = np.asarray(waypoints, dtype=float)
    n = int(round(duration / dt)) + 1
    w = np.radians(max_turn_rate_deg)
    p = np.zeros((n, 2))
    v = np.zeros((n, 2))
    a = np.zeros((n - 1, 2))
    psi = np.zeros(n)
    p[0] = wps[0]
    idx = 1
    d = wps[idx] - p[0]
    psi[0] = np.arctan2(d[0], d[1])
    v[0] = speed * np.array([np.sin(psi[0]), np.cos(psi[0])])
    for k in range(n - 1):
        if idx < len(wps) - 1 and np.hypot(*(wps[idx] - p[k])) < switch_radius:
            idx += 1
        tgt = wps[idx]
        bearing = np.arctan2(tgt[0] - p[k, 0], tgt[1] - p[k, 1])
        psi[k + 1] = psi[k] + np.clip(_wrap(bearing - psi[k]), -w * dt, w * dt)
        v[k + 1] = speed * np.array([np.sin(psi[k + 1]), np.cos(psi[k + 1])])
        a[k] = (v[k + 1] - v[k]) / dt
        p[k + 1] = p[k] + v[k] * dt + 0.5 * a[k] * dt * dt
    return Truth(t=np.arange(n) * dt, p=p, v=v, a=a, heading=psi, dt=dt)


def simulate_imu(a_true: np.ndarray, dt: float, bias_std: float = 0.004,
                 accel_noise_std: float = 0.002, bias_rw_std: float = 2e-5,
                 rng: np.random.Generator | None = None):
    """Accelerometer model: a_meas = a_true + bias(t) + white noise.

    bias_std         1-sigma of the constant turn-on bias per axis [m/s^2] (0.004 ~ 0.4 mg)
    accel_noise_std  per-sample white noise [m/s^2]
    bias_rw_std      bias random walk [m/s^2 / sqrt(s)]
    Returns (a_meas, bias_true) with shape (N-1, 2).
    """
    rng = rng or np.random.default_rng(0)
    m = a_true.shape[0]
    b0 = rng.normal(0.0, bias_std, size=2)
    bias = b0 + np.cumsum(rng.normal(0.0, bias_rw_std * np.sqrt(dt), size=(m, 2)), axis=0)
    a_meas = a_true + bias + rng.normal(0.0, accel_noise_std, size=(m, 2))
    return a_meas, bias


def dead_reckon(p0, v0, a_meas: np.ndarray, dt: float):
    """Pure INS: integrate measured acceleration with no aiding. Returns (p, v)."""
    n = a_meas.shape[0] + 1
    p = np.zeros((n, 2))
    v = np.zeros((n, 2))
    p[0], v[0] = p0, v0
    for k in range(n - 1):
        p[k + 1] = p[k] + v[k] * dt + 0.5 * a_meas[k] * dt * dt
        v[k + 1] = v[k] + a_meas[k] * dt
    return p, v


def terrain_measurements(dem: DEM, p_true: np.ndarray, sigma: float = 3.0,
                         baro_bias: float = 8.0, rng: np.random.Generator | None = None):
    """Simulated 'terrain height under the vehicle' from baro altitude minus radar-altimeter height.

    measured = true terrain + constant baro bias + white noise (radar + baro).
    NaN where the vehicle is outside the DEM.
    """
    rng = rng or np.random.default_rng(0)
    z = dem.height(p_true[:, 0], p_true[:, 1])
    return z + baro_bias + rng.normal(0.0, sigma, size=z.shape)
