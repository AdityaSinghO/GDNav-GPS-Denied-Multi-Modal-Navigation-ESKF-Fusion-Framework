import numpy as np

from gdnav.pipeline import run_fusion, summarise
from gdnav.world import build_world

W = build_world(seed=3, size_m=3000.0, duration=300.0, flat_west_fraction=0.3, featureless_east_fraction=0.25)


def test_fusion_beats_ins_only_without_wrong_fixes():
    ins = summarise(run_fusion(W, label="A"))
    both = summarise(run_fusion(W, use_tan=True, use_san=True, label="D"))
    assert both["rmse_m"] < 0.25 * ins["rmse_m"]
    assert both["SAN_wrong"] == 0 and both["TAN_wrong"] == 0
    assert both["SAN_accepted"] >= 10


def test_tan_alone_helps_where_terrain_has_relief():
    ins = summarise(run_fusion(W, label="A"))
    tan = summarise(run_fusion(W, use_tan=True, label="B"))
    assert tan["TAN_accepted"] >= 1 and tan["TAN_wrong"] == 0
    assert tan["rmse_m"] < ins["rmse_m"]


def test_runs_are_reproducible():
    a = run_fusion(W, use_tan=True, seed=7).est_p
    b = run_fusion(W, use_tan=True, seed=7).est_p
    assert np.array_equal(a, b)
