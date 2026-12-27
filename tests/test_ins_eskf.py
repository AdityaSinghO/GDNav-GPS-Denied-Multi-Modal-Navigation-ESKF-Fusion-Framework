import numpy as np
import pytest

from gdnav.eskf import HorizontalESKF
from gdnav.sim import dead_reckon, fly_waypoints, simulate_imu

WPS = [(700, 700), (5300, 700), (5300, 1800), (700, 1800)]


def test_flight_is_bounded_and_constant_speed():
    tr = fly_waypoints(WPS, speed=25.0, duration=400)
    assert np.allclose(np.hypot(*tr.v.T), 25.0)
    assert tr.p.min() > 0 and tr.p.max() < 6000


def test_noise_free_imu_reproduces_truth_exactly():
    tr = fly_waypoints(WPS, duration=300)
    p, v = dead_reckon(tr.p[0], tr.v[0], tr.a, tr.dt)
    assert np.allclose(p, tr.p, atol=1e-6) and np.allclose(v, tr.v, atol=1e-9)


def test_constant_bias_gives_half_b_t_squared():
    tr = fly_waypoints(WPS, duration=300)
    b = np.array([0.01, -0.02])
    p, _ = dead_reckon(tr.p[0], tr.v[0], tr.a + b, tr.dt)
    n = 300
    assert np.allclose(p[-1] - tr.p[-1], 0.5 * b * n * n, rtol=1e-6)


def _run_filter(seed, fix_every=10, fix_sigma=3.0, duration=600):
    rng = np.random.default_rng(seed)
    tr = fly_waypoints(WPS + [(700, 2900), (5300, 2900)], duration=duration)
    a_meas, bias = simulate_imu(tr.a, tr.dt, bias_std=0.01, rng=rng)
    kf = HorizontalESKF(tr.p[0], tr.v[0], pos_std=1.0, bias_std=0.015)
    err, nees = [], []
    for k in range(len(a_meas)):
        kf.predict(a_meas[k], tr.dt)
        j = k + 1
        if j % fix_every == 0:
            kf.update_position(tr.p[j] + rng.normal(0, fix_sigma, 2), fix_sigma ** 2)
        err.append(np.hypot(*(kf.p - tr.p[j])))
        if j > 60:
            nees.append(kf.nees(tr.p[j]))
    return np.array(err), np.array(nees), kf.b - bias[-1]


def test_filter_bounds_error_and_learns_bias():
    err, _, bias_err = _run_filter(0)
    assert np.sqrt(np.mean(err[60:] ** 2)) < 6.0
    assert np.all(np.abs(bias_err) < 0.002)


def test_filter_is_statistically_consistent():
    means = [_run_filter(s)[1].mean() for s in range(12)]
    assert 1.0 < np.mean(means) < 4.0   # expected value is 2 for a 2-D position error


def test_outlier_fix_is_gated_and_state_untouched():
    kf = HorizontalESKF([0, 0], [10, 0], pos_std=5.0)
    before = (kf.p.copy(), kf.P.copy())
    accepted, nis = kf.update_position([500.0, 0.0], 9.0)
    assert not accepted and nis > 9.21
    assert np.array_equal(kf.p, before[0]) and np.array_equal(kf.P, before[1])
    accepted, _ = kf.update_position([4.0, -3.0], 9.0)
    assert accepted
