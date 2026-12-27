import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from gdnav.dem import DEM, synthetic_dem  # noqa: E402
from gdnav.mock_visloc import make_mock_site  # noqa: E402
from gdnav.pipeline import summarise  # noqa: E402
from gdnav.realrun import RealFusionConfig, build_real_run, flight_segments, run_real_fusion  # noqa: E402
from gdnav.sim import dead_reckon  # noqa: E402
from gdnav.visloc import load_site  # noqa: E402
from gdnav.visloc_eval import calibrate, calibration_from_json, calibration_to_json  # noqa: E402


def test_flight_segments_split_where_the_clock_jumps_back():
    t = np.concatenate([np.arange(40) * 3.0, np.arange(35) * 3.0 + 10.0])      # second stretch restarts earlier
    segs = flight_segments(t, gap_s=20.0, min_photos=30)
    assert [len(s) for s in segs] == [40, 35]
    for s_ in segs:
        assert np.all(np.diff(t[s_]) > 0)


def test_build_real_run_survives_repeated_and_jumbled_timestamps(tmp_path):
    root = str(tmp_path / "UAV_VisLoc_dataset")
    info = make_mock_site(root, "01", n_photos=44, seed=3, yaw_sign=1, yaw_offset_deg=10.0, flight=True)
    import os
    p = os.path.join(root, "01", "01.csv")
    lines = open(p).read().splitlines()
    rows = [l.split(",") for l in lines[1:]]
    rows[10][2] = rows[9][2]                                   # a repeated timestamp
    rows[20][2], rows[21][2] = rows[21][2], rows[20][2]        # two photos out of order (clock goes backwards once)
    open(p, "w").write("\n".join([lines[0]] + [",".join(r) for r in rows]) + "\n")
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    cal = calibrate(site, n_frames=6, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    rr = build_real_run(site, cal, None, min_photos=8, dt=0.5)       # must not raise 'x must be increasing'
    assert np.all(np.diff(rr.truth.t) > 0) and len(rr.photo_idx) >= 8


def test_flight_segments_split_at_gaps():
    t = np.concatenate([np.arange(40) * 3.0, 500 + np.arange(35) * 3.0, 2000 + np.arange(5) * 3.0])
    segs = flight_segments(t, gap_s=20.0, min_photos=30)
    assert [len(s) for s in segs] == [40, 35]


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("UAV_VisLoc_flight"))
    info = make_mock_site(root, "01", n_photos=44, seed=3, yaw_sign=1, yaw_offset_deg=10.0, flight=True)
    site = load_site(root, "01", map_gsd=1.0, cache_dir=root + "/cache")
    k = info["k_true"]
    cal = calibrate(site, n_frames=8, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    size = 3000.0
    z = synthetic_dem(size, 20.0, relief_m=60.0, seed=3).z
    dem = DEM(z, e0=-size / 2, n0=size / 2, res=20.0)
    return site, cal, dem


def test_map_cache_gives_identical_map(tmp_path):
    root = str(tmp_path / "UAV_VisLoc_dataset")
    make_mock_site(root, "01", n_photos=6, seed=2)
    cache = str(tmp_path / "cache")
    first = load_site(root, "01", 1.0, cache_dir=cache)
    second = load_site(root, "01", 1.0, cache_dir=cache)            # served from the cache file
    assert np.array_equal(first.ref.image, second.ref.image) and first.ref.e0 == second.ref.e0


def test_real_run_truth_is_consistent(flight):
    site, cal, dem = flight
    rr = build_real_run(site, cal, dem, dt=0.5, seed=1)
    tr = rr.truth
    assert rr.track_dev_m < 2.0                                   # kinematic truth hugs the smoothed track
    p, _ = dead_reckon(tr.p[0], tr.v[0], tr.a, tr.dt)
    assert np.allclose(p, tr.p, atol=1e-6)                        # noise-free IMU reproduces the truth exactly
    assert np.all(np.abs(rr.photo_shift) <= 0.25 + 1e-9) and len(rr.photo_idx) == len(rr.photo_step)


def test_san_fusion_bounds_the_drift_on_a_real_layout_flight(flight):
    site, cal, dem = flight
    rr = build_real_run(site, cal, dem, dt=0.5, seed=1, bias_std=0.03)
    cfg = RealFusionConfig(san_max_radius=250.0)
    a = summarise(run_real_fusion(rr, cfg=cfg, label="A"), skip=40)
    c = summarise(run_real_fusion(rr, use_san=True, cfg=cfg, label="C"), skip=40)
    assert a["rmse_m"] > 30.0                                      # INS alone drifts
    assert c["SAN_accepted"] >= 10 and c["SAN_wrong"] == 0
    assert c["rmse_m"] < 0.25 * a["rmse_m"]


def test_tan_fusion_helps_on_a_real_layout_flight(flight):
    site, cal, dem = flight
    rr = build_real_run(site, cal, dem, dt=0.5, seed=1, bias_std=0.03)
    cfg = RealFusionConfig(tan_window_s=45.0, tan_period_s=20.0)
    a = summarise(run_real_fusion(rr, cfg=cfg, label="A"), skip=40)
    b = summarise(run_real_fusion(rr, use_tan=True, cfg=cfg, label="B"), skip=40)
    assert b["TAN_accepted"] >= 1 and b["TAN_wrong"] == 0
    assert b["rmse_m"] < a["rmse_m"]


def test_calibration_json_roundtrip(flight, tmp_path):
    _, cal, _ = flight
    path = str(tmp_path / "cal.json")
    calibration_to_json(cal, path)
    back = calibration_from_json(path)
    assert back == cal


def test_big_jump_gate_blocks_corrections_with_too_few_inliers(flight):
    site, cal, dem = flight
    rr = build_real_run(site, cal, dem, dt=0.5, seed=1, bias_std=0.03)
    strict = RealFusionConfig(san_max_radius=250.0, san_jump_m=0.0, san_jump_min_inliers=10 ** 6)   # refuse everything
    res = run_real_fusion(rr, use_san=True, cfg=strict, label="C")
    s_ = summarise(res, skip=40)
    a = summarise(run_real_fusion(rr, cfg=strict, label="A"), skip=40)
    assert s_["SAN_accepted"] == 0 and s_["rmse_m"] == pytest.approx(a["rmse_m"])
    assert any(e.reason == "big jump, few inliers" for e in res.events)
