import numpy as np

from gdnav.dem import synthetic_dem
from gdnav.sim import terrain_measurements
from gdnav.tan import TerrainParticleFilter, tercom_fix

DEM = synthetic_dem(6000, 20.0, relief_m=60.0, seed=1)
FLAT = synthetic_dem(6000, 20.0, relief_m=60.0, flat_west_fraction=0.5, seed=1)
T = np.arange(60)
TRUE = np.stack([2000 + 17.0 * T, 2500 + 17.0 * T], 1)


def test_tercom_recovers_an_off_grid_offset():
    rng = np.random.default_rng(0)
    off = np.array([173.0, -231.0])
    fix = tercom_fix(DEM, TRUE - off, terrain_measurements(DEM, TRUE, 3.0, 8.0, rng), 500, 20.0)
    assert fix.ok
    assert np.hypot(*(fix.position - TRUE[-1])) < 15.0


def test_tercom_ignores_constant_baro_bias():
    rng = np.random.default_rng(1)
    off = np.array([-120.0, 80.0])
    for bias in (0.0, 60.0):
        fix = tercom_fix(DEM, TRUE - off, terrain_measurements(DEM, TRUE, 3.0, bias, rng), 500, 20.0)
        assert fix.ok and np.hypot(*(fix.position - TRUE[-1])) < 15.0


def test_tercom_declines_on_flat_terrain():
    rng = np.random.default_rng(2)
    path = np.stack([800 + 17.0 * T, 2500 + 0.0 * T], 1)
    fix = tercom_fix(FLAT, path - [100, 100], terrain_measurements(FLAT, path, 3.0, 8.0, rng), 500, 20.0)
    assert not fix.ok and fix.position is None


def test_tercom_declines_when_profile_matches_nothing():
    rng = np.random.default_rng(3)
    other = synthetic_dem(6000, 20.0, relief_m=60.0, seed=99)   # a different world entirely
    fix = tercom_fix(other, TRUE - [100, 100], terrain_measurements(DEM, TRUE, 3.0, 8.0, rng), 500, 20.0)
    assert not fix.ok


def test_particle_filter_converges_despite_baro_bias():
    rng = np.random.default_rng(4)
    path = np.stack([1500 + 20.0 * np.arange(150), 1500 + 15.0 * np.arange(150)], 1)
    meas = terrain_measurements(DEM, path, 3.0, 8.0, rng)
    off = np.array([180.0, -240.0])
    pf = TerrainParticleFilter(DEM, path[0] - off, init_std=300, n=4000, meas_sigma=5.0, seed=5)
    for k in range(1, 150):
        pf.predict(path[k] - path[k - 1])
        pf.update(meas[k])
    mean, cov = pf.estimate()
    assert np.hypot(*(mean - path[-1])) < 10.0
    assert np.sqrt(np.trace(cov) / 2) < 15.0
