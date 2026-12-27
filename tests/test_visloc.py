import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_bounds  # noqa: E402

from gdnav.geo import LocalFrame  # noqa: E402
from gdnav.mock_visloc import make_mock_site  # noqa: E402
from gdnav.visloc import find_site_files, load_satellite_enu, load_site, read_drone_gray  # noqa: E402
from gdnav.visloc_eval import calibrate, evaluate_san, summarise_records, wrap180  # noqa: E402


def test_satellite_georeferencing_with_non_square_pixels(tmp_path):
    """A marker at a known pixel must land at the right lat/lon after resampling to metres."""
    W, H = 400, 300
    left, bottom, right, top = 115.970, 29.700, 115.980, 29.706   # ~970 m x ~670 m
    img = np.full((H, W), 60, np.uint8)
    col, row = 100, 50
    img[row - 4: row + 5, col - 4: col + 5] = 255
    path = str(tmp_path / "s.tif")
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_bounds(left, bottom, right, top, W, H)) as ds:
        for b in (1, 2, 3):
            ds.write(img, b)
    frame = LocalFrame(29.703, 115.975)
    ref = load_satellite_enu(path, frame, 2.0)
    ys, xs = np.nonzero(ref.image > 200)
    e, n = ref.pix_to_enu(xs.mean(), ys.mean())
    lat, lon = frame.to_latlon(e, n)
    exp_lon = left + (col + 0.5) / W * (right - left)
    exp_lat = top - (row + 0.5) / H * (top - bottom)
    assert abs(lon - exp_lon) * 96000 < 3.0 and abs(lat - exp_lat) * 111000 < 3.0   # metres


def test_adjacent_satellite_tiles_mosaic_into_one_enu_reference(tmp_path):
    from rasterio.transform import from_bounds

    frame = LocalFrame(30.005, 120.010)
    paths = []
    for name, left, value in (("west.tif", 120.0, 40), ("east.tif", 120.01, 210)):
        path = str(tmp_path / name)
        img = np.full((100, 100), value, dtype=np.uint8)
        with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1,
                           dtype="uint8", crs="EPSG:4326",
                           transform=from_bounds(left, 30.0, left + 0.01, 30.01, 100, 100)) as ds:
            ds.write(img, 1)
        paths.append(path)

    ref = load_satellite_enu(paths, frame, gsd=5.0)
    for lon, expected in ((120.005, 40), (120.015, 210)):
        e, n = frame.to_enu(30.005, lon)
        col, row = ref.enu_to_pix(e, n)
        assert float(ref.image[int(round(row)), int(round(col))]) == pytest.approx(expected, abs=2)


def test_localizer_accepts_narrow_strip_map_when_real_photo_footprint_fits():
    from gdnav.san import ReferenceMap, SceneLocalizer

    class FixedMatcher:
        def match(self, query, crop, mask0=None):
            p0 = np.array([[12, 12], [30, 12], [12, 30], [30, 30],
                           [20, 15], [25, 20], [15, 25], [28, 28]], dtype=np.float32)
            p1 = p0 + np.array([10, 5], dtype=np.float32)
            return p0, p1

    # Physical map is 600m by 40m; the rotated square query canvas is larger than
    # the strip width, but the unrotated camera footprint (40m by 20m) fits.
    ref = ReferenceMap(np.full((40, 600), 100, dtype=np.uint8), 0.5, 39.5, 1.0)
    loc = SceneLocalizer(ref, FixedMatcher(), min_inliers=8, max_scale_dev=0.2, max_rot_deg=20)
    fix = loc.localize(np.full((100, 200), 100, dtype=np.uint8), 0.2, 0.0,
                       np.array([300.0, 20.0]), search_radius_m=1.0)
    assert fix is not None


def test_localizer_can_reject_a_low_inlier_ratio_fit():
    from gdnav.san import ReferenceMap, SceneLocalizer

    class MostlyOutlierMatcher:
        def match(self, query, crop, mask0=None):
            rng = np.random.default_rng(42)
            inlier_q = rng.uniform(30, 120, (12, 2)).astype(np.float32)
            inlier_r = inlier_q + np.array([80, 60], dtype=np.float32)
            outlier_q = rng.uniform(0, 250, (28, 2)).astype(np.float32)
            outlier_r = rng.uniform(0, 250, (28, 2)).astype(np.float32)
            return np.vstack([inlier_q, outlier_q]), np.vstack([inlier_r, outlier_r])

    image = np.random.default_rng(3).integers(0, 255, (800, 800), dtype=np.uint8)
    loc = SceneLocalizer(ReferenceMap(image, 0.0, 800.0, 1.0), MostlyOutlierMatcher(),
                         min_inliers=8, max_scale_dev=0.5, max_rot_deg=30,
                         min_inlier_ratio=0.5)
    fix = loc.localize(image[:200, :200], 1.0, 0.0, np.array([400.0, 400.0]), 100.0)
    assert fix is None and loc.last_reason.startswith("low inlier ratio")


def test_demo_calibration_and_evaluation_frames_are_disjoint(mock):
    from scripts.demo_san import calibration_eval_split

    root, _ = mock
    site = load_site(root, "01", map_gsd=1.0)
    calib_idx, eval_idx = calibration_eval_split(site, n_calib=8, n_eval=20)
    assert len(calib_idx) == 8 and len(eval_idx) == 16
    assert not (set(calib_idx) & set(eval_idx))


def test_temporal_gate_rejects_an_isolated_weak_jump():
    from scripts.demo_san import apply_temporal_gate

    records = [
        dict(ok=True, raw_ok=True, time_s=0.0, loc_pos=np.array([0.0, 0.0]),
             innovation_m=5.0, inliers=20, inlier_ratio=0.5, inlier_coverage=0.1),
        dict(ok=True, raw_ok=True, time_s=1.0, loc_pos=np.array([10.0, 0.0]),
             innovation_m=4.0, inliers=25, inlier_ratio=0.6, inlier_coverage=0.1),
        dict(ok=True, raw_ok=True, time_s=2.0, loc_pos=np.array([500.0, 0.0]),
             innovation_m=120.0, inliers=8, inlier_ratio=0.05, inlier_coverage=0.01),
    ]
    filtered = apply_temporal_gate(records, max_speed_mps=45.0, slack_m=30.0)
    assert filtered[0]["ok"] and filtered[1]["ok"]
    assert not filtered[2]["ok"] and filtered[2]["temporal_rejected"]


def test_heading_candidates_with_comparable_distant_fixes_are_ambiguous():
    from types import SimpleNamespace

    from scripts.demo_san import choose_unambiguous_candidate

    def candidate(position, inliers):
        return {"fix": SimpleNamespace(position=np.asarray(position), n_inliers=inliers,
                                       inlier_ratio=0.5, inlier_coverage=0.1,
                                       median_reproj_px=0.5)}

    best, ambiguous = choose_unambiguous_candidate(
        [candidate([0, 0], 24), candidate([120, 10], 23)],
        min_separation_m=20.0, ambiguity_margin=0.15)
    assert ambiguous and best["fix"].n_inliers == 24

    best, ambiguous = choose_unambiguous_candidate(
        [candidate([0, 0], 24), candidate([120, 10], 10)],
        min_separation_m=20.0, ambiguity_margin=0.15)
    assert not ambiguous and best["fix"].n_inliers == 24


def test_evaluate_san_honors_explicit_frame_indices(mock, monkeypatch):
    import gdnav.visloc_eval as ve

    root, _ = mock
    site = load_site(root, "01", map_gsd=1.0)
    cal = ve.Calibration(5e-4, "course", 1, 0.0, 0.0, 0, tilt=False)

    class NoFixLocalizer:
        def __init__(self, *args, **kwargs):
            self.last_reason = "test no-fix"

        def localize(self, *args, **kwargs):
            return None

    monkeypatch.setattr(ve, "SceneLocalizer", NoFixLocalizer)
    records = ve.evaluate_san(site, cal, matcher=object(), reduce=8, verbose=False,
                              frame_indices=[2, 7])
    assert [r["i"] for r in records] == [2, 7]


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("UAV_VisLoc_dataset"))
    info = make_mock_site(root, "01", n_photos=24, seed=0)
    return root, info


def test_loader_reads_the_real_layout(mock):
    root, info = mock
    site = load_site(root, "01", map_gsd=1.0)
    assert len(site) == 24 and site.pos.shape == (24, 2)
    assert site.t[0] == 0 and np.all(np.diff(site.t) > 0)
    assert os.path.exists(site.paths[0]) and read_drone_gray(site.paths[0], 4).shape == (300, 400)
    assert site.ref.image.shape[0] > 1000 and 1000 < site.ref.image.shape[1] < 1300
    with pytest.raises(FileNotFoundError):
        find_site_files(root, "99")


def test_loader_accepts_a_custom_reference_map_override(mock, tmp_path):
    root, _ = mock
    _, satellite_path, _ = find_site_files(root, "01")
    site = load_site(root, "01", map_gsd=1.0, cache_dir=str(tmp_path / "cache"),
                     reference_map=satellite_path)
    assert site.ref.image.size > 0
    assert any("custom_" in name for name in os.listdir(tmp_path / "cache"))


def test_corrupt_map_cache_is_rebuilt_atomically(mock, tmp_path):
    root, _ = mock
    cache_dir = tmp_path / "cache"
    site = load_site(root, "01", map_gsd=1.0, cache_dir=str(cache_dir))
    cache_path = cache_dir / "site01_gsd1.0.npz"
    cache_path.write_bytes(b"interrupted cache")
    rebuilt = load_site(root, "01", map_gsd=1.0, cache_dir=str(cache_dir))
    assert rebuilt.ref.image.shape == site.ref.image.shape
    with np.load(cache_path) as archive:
        assert archive["img"].shape == site.ref.image.shape


def test_calibration_discovers_gsd_and_yaw_convention(mock):
    root, info = mock
    site = load_site(root, "01", map_gsd=1.0)
    cal = calibrate(site, n_frames=10, verbose=False)
    assert cal.k_gsd == pytest.approx(info["k_true"], rel=0.12)
    assert cal.spread_deg < 8.0
    # whichever yaw column it picked, the calibrated heading must reproduce the true heading
    err = [abs(float(wrap180(cal.heading_deg(site, i) - info["heading"][i]))) for i in range(len(site))]
    assert np.max(err) < 8.0


def test_san_on_mock_real_layout_photos(mock):
    root, info = mock
    site = load_site(root, "01", map_gsd=1.0)
    cal = calibrate(site, n_frames=10, verbose=False)
    rec = evaluate_san(site, cal, n_frames=20, prior_std=60.0, radius=250.0, verbose=False)
    s = summarise_records(rec)
    assert s["success_rate"] >= 0.7 and s["wrong_fixes"] == 0 and s["median_err_m"] < 5.0


def test_site_without_yaw_columns_and_agl_from_dem(tmp_path):
    """Real site 07 has no Phi1/Phi2 columns; the loader must cope. Also: height above ground via a DEM."""
    from gdnav.dem import DEM
    from gdnav.visloc import attach_dem

    root = str(tmp_path / "UAV_VisLoc_dataset")
    make_mock_site(root, "07", n_photos=6, seed=1)
    p = os.path.join(root, "07", "07.csv")
    lines = open(p).read().strip().splitlines()
    open(p, "w", newline="").write("\r\n".join(",".join(l.split(",")[:6]) for l in lines) + "\r\n")   # CRLF like the real files
    site = load_site(root, "07", map_gsd=1.0)
    assert len(site) == 6 and np.all(np.isnan(site.phi1)) and np.all(np.isnan(site.phi2))
    assert np.allclose(site.agl(), site.height)                  # no DEM yet -> raw height
    z = 100.0 + 0.05 * np.add.outer(-np.arange(200) * 20.0, np.arange(200) * 20.0)   # a gentle slope
    dem = DEM(z, e0=-2000.0, n0=2000.0, res=20.0)
    attach_dem(site, dem)
    assert np.allclose(site.agl(), site.height - dem.height(site.pos[:, 0], site.pos[:, 1]))
    assert site.agl().min() < site.height.min()


def test_degenerate_collapsed_fit_is_rejected():
    """A similarity fit with scale ~0 (all points collapsed) must never pass the geometry gate."""
    import cv2

    from gdnav.san import ReferenceMap, SceneLocalizer

    class CollapsingMatcher:           # claims 40 'matches' that all map to one spot -> RANSAC gives scale ~ 0
        def match(self, a, b, mask0=None):
            rng = np.random.default_rng(0)
            p0 = rng.uniform(50, 150, (40, 2)).astype(np.float32)
            p1 = (np.array([[100.0, 100.0]]) + rng.normal(0, 0.5, (40, 2))).astype(np.float32)
            return p0, p1

    img = np.random.default_rng(1).integers(0, 255, (800, 800), dtype=np.uint8)
    loc = SceneLocalizer(ReferenceMap(img, 0.0, 800.0, 1.0), CollapsingMatcher(), min_inliers=10, max_scale_dev=5.0,
                         max_rot_deg=181.0)
    assert loc.localize(img[:200, :200], 1.0, 0.0, np.array([400.0, 400.0]), 100.0) is None
    assert "inconsistent geometry" in loc.last_reason


def test_calibration_with_heading_hypotheses(mock):
    """The path used for matchers that are not rotation invariant (LightGlue): headings tried one by one."""
    root, info = mock
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    cal = calibrate(site, n_frames=6, k_grid=(0.8 * k, k, 1.25 * k), rotation_steps=8, verbose=False)
    assert cal.k_gsd == pytest.approx(k, rel=0.15) and cal.spread_deg < 10.0


@pytest.fixture(scope="module")
def mock_offset(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("UAV_VisLoc_dataset_offset"))
    # like the real data: heading = Phi1 + ~14 deg, Phi2 ~ Phi1 + 15, and the recorded GPS is ~22 m off the map
    info = make_mock_site(root, "01", n_photos=24, seed=2, yaw_sign=1, yaw_offset_deg=14.0,
                          gps_offset_m=(18.0, -12.0))
    return root, info


def test_calibration_finds_constant_gps_offset_with_csv_headings(mock_offset):
    root, info = mock_offset
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    cal = calibrate(site, n_frames=8, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    # recorded GPS = truth + (18, -12), so (fix - recorded) = (-18, +12)
    assert cal.offset_en == pytest.approx((-18.0, 12.0), abs=3.0)
    assert cal.sign == 1 and cal.yaw_source in ("phi1", "phi2") and cal.spread_deg < 8.0
    rec = evaluate_san(site, cal, n_frames=16, prior_std=60.0, radius=250.0, verbose=False)
    s = summarise_records(rec)
    assert s["success_rate"] >= 0.7 and s["wrong_fixes"] == 0
    assert s["median_err_m"] < 3.0 and s["median_raw_err_m"] > 15.0      # offset removed vs not removed


def test_textured_selection_skips_blank_photos(tmp_path):
    import cv2

    from gdnav.visloc_eval import textured_idx

    root = str(tmp_path / "UAV_VisLoc_dataset")
    make_mock_site(root, "01", n_photos=16, seed=4)
    site = load_site(root, "01", map_gsd=1.0)
    blank = [0, 1, 2, 3, 8, 9]                        # pretend these photos are open water
    for i in blank:
        cv2.imwrite(site.paths[i], np.full((300, 400, 3), 120, np.uint8))
    chosen = textured_idx(site, 4, pool_factor=4)
    assert len(chosen) >= 3 and not (set(chosen.tolist()) & set(blank))


def test_normalise_frame_low_pass_filters_before_shrinking():
    from gdnav.san import normalise_frame

    rng = np.random.default_rng(0)
    noise = rng.normal(128, 40, (480, 640)).clip(0, 255).astype(np.uint8)       # worst-case fine texture
    img, mask, _ = normalise_frame(noise, 0.0, 0.25, 1.0)                        # shrink by 4x
    inside = img[mask > 0].astype(float)
    assert inside.std() < 20.0        # aliased (unfiltered) shrinking would keep ~40


def test_tilt_analysis_detects_a_tilt_explained_discrepancy():
    from types import SimpleNamespace

    from gdnav.visloc_eval import tilt_analysis

    rng = np.random.default_rng(0)
    n = 30
    pitch, roll = rng.normal(0, 2.5, n), rng.normal(0, 2.5, n)
    height = np.full(n, 380.0)
    site = SimpleNamespace(pitch=pitch, roll=roll, agl=lambda: height)
    heading = rng.uniform(0, 360, n)
    psi = np.radians(heading)
    fwd = height * np.tan(np.radians(pitch)) + rng.normal(0, 1.0, n)       # photo centre displaced along the lean
    right = height * np.tan(np.radians(roll)) + rng.normal(0, 1.0, n)
    d = np.stack([fwd * np.sin(psi) + right * np.cos(psi), fwd * np.cos(psi) - right * np.sin(psi)], 1)
    recs = [dict(i=i, ok=True, d=d[i], heading=heading[i]) for i in range(n)]
    out = tilt_analysis(site, recs)
    assert out["forward~pitch"][0] > 0.95 and out["forward~pitch"][1] == pytest.approx(1.0, abs=0.1)
    assert out["right~roll"][0] > 0.95 and abs(out["forward~roll"][0]) < 0.5


def test_tilt_correction_recovers_the_ground_point(tmp_path):
    """Recorded position = drone position, photo centre displaced by height x tan(tilt): correcting for it
    must cut the error versus the recorded position."""
    root = str(tmp_path / "UAV_VisLoc_dataset")
    info = make_mock_site(root, "01", n_photos=24, seed=6, yaw_sign=1, yaw_offset_deg=14.0, tilt_std_deg=3.0)
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    kw = dict(n_frames=8, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    cal_on = calibrate(site, tilt=True, **kw)
    s_on = summarise_records(evaluate_san(site, cal_on, n_frames=16, prior_std=60.0, radius=250.0, verbose=False))
    cal_off = calibrate(site, tilt=False, **kw)
    s_off = summarise_records(evaluate_san(site, cal_off, n_frames=16, prior_std=60.0, radius=250.0, verbose=False))
    assert s_on["success_rate"] >= 0.7 and s_on["median_err_m"] < 3.0
    assert s_off["median_err_m"] > 2.0 * s_on["median_err_m"] and s_on["median_raw_err_m"] > 8.0


def test_offset_fixed_in_the_photo_frame_is_detected_and_removed(tmp_path):
    """Real site 03 showed errors alternating between legs flown in opposite directions: an offset that turns with
    the heading (forward/right), not one fixed on the map. The calibration must tell the two apart."""
    root = str(tmp_path / "UAV_VisLoc_dataset")
    info = make_mock_site(root, "01", n_photos=28, seed=8, yaw_sign=1, yaw_offset_deg=14.0, gps_lag_fr=(14.0, -3.0))
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    cal = calibrate(site, n_frames=10, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    assert cal.offset_frame == "photo"
    assert cal.offset_fr == pytest.approx((14.0, -3.0), abs=3.0)
    s = summarise_records(evaluate_san(site, cal, n_frames=20, prior_std=60.0, radius=250.0, verbose=False))
    assert s["success_rate"] >= 0.7 and s["median_err_m"] < 3.0 and s["median_raw_err_m"] > 8.0


def test_height_above_ground_is_floored_and_bad_scale_is_rejected():
    from types import SimpleNamespace

    from gdnav.san import normalise_frame
    from gdnav.visloc import Site

    site = SimpleNamespace(height=np.array([400.0, 300.0]), ground=np.array([100.0, 340.0]), agl_mode="dem")
    agl = Site.agl(site)
    assert agl[0] == 300.0 and agl[1] == 30.0                     # the impossible -40 m is floored
    with pytest.raises(ValueError):
        normalise_frame(np.zeros((10, 10), np.uint8), 0.0, -1.0, 1.0)


def test_agl_const_mode_uses_one_robust_value():
    from types import SimpleNamespace

    from gdnav.visloc import Site

    site = SimpleNamespace(height=np.array([500.0, 600.0, 520.0, 800.0]), ground=np.array([100.0, 600.0, 120.0, 400.0]),
                           agl_mode="const")
    agl = Site.agl(site)
    assert np.allclose(agl, 400.0) and agl.shape == (4,)          # median of the sane values (400, 400, 400); the 0 m one ignored


def test_choose_agl_mode():
    from gdnav.visloc import choose_agl_mode

    steady = np.random.default_rng(0).normal(380.0, 12.0, 300)
    assert choose_agl_mode(steady) == "dem"
    erratic = np.concatenate([np.full(250, 340.0), np.linspace(-6, 343, 50)])         # like Zhuxi: some photos ~0 or negative
    assert choose_agl_mode(erratic) == "const"
    assert choose_agl_mode(np.random.default_rng(1).uniform(60, 600, 300)) == "const"   # huge spread


def test_photo_downscale_keeps_the_scale_consistent(tmp_path):
    root = str(tmp_path / "UAV_VisLoc_dataset")
    info = make_mock_site(root, "01", n_photos=24, seed=5, yaw_sign=1, yaw_offset_deg=10.0)
    site = load_site(root, "01", map_gsd=1.0)
    k = info["k_true"]
    cal = calibrate(site, n_frames=8, k_grid=(0.8 * k, k, 1.25 * k), hypotheses="csv", verbose=False)
    for f in (1.0, 2.0):
        s = summarise_records(evaluate_san(site, cal, n_frames=14, prior_std=40.0, radius=200.0, verbose=False,
                                           photo_downscale=f))
        assert s["success_rate"] >= 0.6 and s["median_err_m"] < 4.0 and s["wrong_fixes"] == 0
