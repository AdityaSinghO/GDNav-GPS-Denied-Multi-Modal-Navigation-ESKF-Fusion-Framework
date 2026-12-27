import numpy as np
import pytest

from gdnav.san import ReferenceMap, SceneLocalizer, normalise_frame
from gdnav.synth import appearance_variant, render_frame, synthetic_satellite_map
from gdnav.world import _flatten_region

SIZE, GSD = 1500, 2.0
BASE = synthetic_satellite_map(SIZE, seed=3)
REF = ReferenceMap(BASE, 0.0, SIZE * GSD, GSD)
SEEN = ReferenceMap(appearance_variant(BASE, seed=5), 0.0, SIZE * GSD, GSD)


def _trials(source, n=10, heading_err_deg=0.0, noise=0.0, seed=0, ref=REF):
    rng = np.random.default_rng(seed)
    loc = SceneLocalizer(ref)
    out = []
    for _ in range(n):
        e, n_ = rng.uniform(900, 2100, 2)
        hd = rng.uniform(0, 2 * np.pi)
        frame = render_frame(source, e, n_, hd, 1.26, (640, 480), noise_std=noise, blur_sigma=1.0 if noise else 0, rng=rng)
        ins = np.array([e, n_]) + rng.normal(0, 120, 2)
        fix = loc.localize(frame, 1.26, hd + np.radians(heading_err_deg * rng.choice([-1, 1])), ins, 400)
        out.append(None if fix is None else float(np.hypot(*(fix.position - [e, n_]))))
    return out


def test_map_pixel_roundtrip():
    c, r = REF.enu_to_pix(1234.0, 2345.0)
    e, n = REF.pix_to_enu(c, r)
    assert (e, n) == pytest.approx((1234.0, 2345.0))


def test_normalised_frame_has_expected_footprint():
    frame = np.full((480, 640), 200, np.uint8)
    img, mask, c = normalise_frame(frame, 0.7, 1.26, 2.0)
    assert img.shape[0] == img.shape[1] and mask[int(c[1]), int(c[0])] == 255
    assert (mask > 0).sum() == pytest.approx(480 * 640 * (1.26 / 2.0) ** 2, rel=0.08)


def test_same_imagery_localises_to_subpixel():
    res = _trials(REF)
    ok = [r for r in res if r is not None]
    assert len(ok) >= 8 and max(ok) < 1.0


def test_different_date_noise_and_heading_error_never_gives_a_wrong_fix():
    res = _trials(SEEN, n=12, heading_err_deg=3.0, noise=4.0, seed=1)
    ok = [r for r in res if r is not None]
    assert len(ok) >= 8          # most frames succeed...
    assert max(ok) < 5.0         # ...and every accepted fix is accurate (declined frames are fine)


def test_featureless_scene_gives_no_fix_rather_than_a_wrong_one():
    flat = ReferenceMap(_flatten_region(BASE, 0), 0.0, SIZE * GSD, GSD)
    res = _trials(flat, n=8, seed=2, ref=flat)
    assert all(r is None or r < 5.0 for r in res)
    assert sum(r is None for r in res) >= 6
