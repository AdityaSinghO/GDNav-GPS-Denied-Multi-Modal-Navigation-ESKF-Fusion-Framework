import json

import numpy as np
import pytest

from gdnav.degrade import add_noise, centre_crop, downscale, ir_proxy, motion_blur
from gdnav.sensor_config import (CameraSpec, SanLimits, VehicleSpec, check, geometry, ins_drift_m, limits_from_json,
                                 seconds_until_drift)


def test_geometry_matches_hand_calculation():
    cam = CameraSpec("t", 2000, 1000, 60.0, 2.0, 1 / 500)
    veh = VehicleSpec("v", 20.0, 400.0)
    g = geometry(cam, veh)
    assert g["gsd_m"] == pytest.approx(2 * 400 * np.tan(np.radians(30)) / 2000)            # 0.2309 m
    assert g["footprint_across_m"] == pytest.approx(g["gsd_m"] * 2000)
    assert g["blur_m"] == pytest.approx(20.0 / 500) and g["blur_px"] == pytest.approx(g["blur_m"] / g["gsd_m"])
    assert g["frame_spacing_m"] == pytest.approx(10.0)
    assert g["overlap_along"] == pytest.approx(1 - 10.0 / g["footprint_along_m"])


def test_drift_and_time_until_drift_are_inverse():
    t = seconds_until_drift(300.0, 5.0)
    assert ins_drift_m(t, 5.0) == pytest.approx(300.0, rel=1e-9)
    assert ins_drift_m(60.0, 20.0) > ins_drift_m(60.0, 5.0) * 3.9


def test_check_flags_each_limit():
    cam = CameraSpec("t", 1280, 960, 60.0, 5.0, 1 / 1000)
    ok = check(cam, VehicleSpec("v", 20.0, 400.0), map_gsd_m=0.3)
    assert ok["ok_blur"] and ok["ok_footprint"]
    slow_shutter = check(CameraSpec("t", 1280, 960, 60.0, 5.0, 1 / 30), VehicleSpec("v", 40.0, 400.0), 0.3)
    assert not slow_shutter["ok_blur"] and not slow_shutter["ok_all"]
    too_coarse = check(cam, VehicleSpec("v", 20.0, 3000.0), 0.3, limits=SanLimits(max_gsd_ratio=8.0))
    assert not too_coarse["ok_resolution"]
    rare_frames = check(CameraSpec("t", 1280, 960, 60.0, 0.01, 1 / 1000), VehicleSpec("v", 20.0, 400.0), 0.3)
    assert not rare_frames["ok_rate"]                                          # 100 s between frames: INS drifts past the window


def test_limits_json_two_levels_and_placeholders(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"strict": {"max_gsd_m": 1.85, "max_blur_m": 3.7},
                             "lenient": {"max_gsd_m": 2.8, "max_blur_m": 3.7, "min_footprint_m": 184.0},
                             "baseline_success": 0.64}))
    strict, lenient = limits_from_json(str(p), "strict"), limits_from_json(str(p), "lenient")
    assert (strict.max_gsd_m, strict.max_blur_m) == (1.85, 3.7) and strict.notes["placeholders"] == ["min_footprint_m"]
    assert lenient.min_footprint_m == 184.0 and lenient.notes["placeholders"] == []
    flat = tmp_path / "old.json"
    flat.write_text(json.dumps({"max_blur_m": 0.7, "min_footprint_m": 90.0}))
    assert limits_from_json(str(flat)).max_blur_m == 0.7                          # older flat files still load


def test_absolute_gsd_limit_is_independent_of_the_map_resolution():
    cam = CameraSpec("t", 1280, 960, 60.0, 5.0, 1 / 1000)
    veh = VehicleSpec("v", 20.0, 1500.0)                                            # GSD about 1.35 m
    lim = SanLimits(max_gsd_m=1.85)
    assert check(cam, veh, 0.3, limits=lim)["ok_resolution"] and check(cam, veh, 0.05, limits=lim)["ok_resolution"]
    assert not check(cam, VehicleSpec("v", 20.0, 2500.0), 0.3, limits=lim)["ok_resolution"]


def test_degradations():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    assert downscale(img, 4.0).shape == (60, 80) and downscale(img, 1.0) is img
    c = centre_crop(img, 0.5)
    assert c.shape == (120, 160) and np.array_equal(c, img[60:180, 80:240])
    mb = motion_blur(img, 9, angle_deg=90.0)
    assert mb.std() < 0.7 * img.std()                                          # smeared
    assert np.abs(np.diff(mb.astype(float), axis=1)).mean() > np.abs(np.diff(mb.astype(float), axis=0)).mean()   # along y only
    assert add_noise(np.full((50, 50), 100, np.uint8), 20.0).std() == pytest.approx(20.0, rel=0.15)
    assert np.array_equal(ir_proxy(img, "invert"), 255 - img)
    assert ir_proxy(img, "lowcontrast").std() < 0.2 * img.std()
    with pytest.raises(ValueError):
        ir_proxy(img, "nope")
