import math
from types import SimpleNamespace

import numpy as np
import pytest

from robot.mat_replay import reading
from spider import mat_slam, memory_map

pytest.importorskip("gtsam")
from spider.mat_belief import alternatives


def test_marginal_weights_include_the_covariance_and_the_new_place_density():
    # One exact landmark and one uncertain one at the same place. The first has the higher peak density.
    mean = np.array([0., 0., 0., 0., 1., 0., 1., 0.])
    p = np.diag([0.25, 0.25, 0., 0., 0., 0., 0.5, 0.5])
    modes = alternatives(mean, p, np.array([1.5, 0.]), np.array([0., 1.5]), 0.01 * np.eye(2),
                         [(0, math.log(2), 4), (1, 0., 0)])
    likelihood = lambda v: math.exp(-0.5 * 0.5 ** 2 / v) / (2 * math.pi * v)
    weights = np.array([0.4 * 2 * likelihood(0.26), 0.4 * likelihood(0.76), 0.2 / 16])
    np.testing.assert_allclose([m.weight for m in modes], weights / weights.sum())
    np.testing.assert_allclose(modes[0].position, [-0.5 * 0.25 / 0.26, 0.])
    np.testing.assert_allclose(modes[0].covariance, np.eye(2) * 0.25 * 0.01 / 0.26)
    np.testing.assert_allclose(modes[-1].position, mean[:2])
    np.testing.assert_allclose(modes[-1].covariance, p[:2, :2])


def test_repeated_view_stays_ambiguous_until_independent_echoes_discriminate():
    # Identical sighting and odometry for both robots. One came home, the other and its disc moved east.
    slam = mat_slam.MatSlam(2, 3, belief=True, confirm=2)
    memory = SimpleNamespace(food=np.zeros((2, 3, 3)), known=np.zeros((2, 3), bool))

    def sense(t, x, angle=0., echo=None, see=False, fresh=True):
        o = reading(t, [[x, 0.]] * 2, angle, distance=float(see))
        o["frame_fresh"] = [fresh, fresh]
        if see:
            o["which"] = [8, 0]
            o["truth"] = {"pos": None, "tags": None}
        if echo is not None:
            o["reading"] = echo
        return slam(o, memory)

    for t in range(4):
        sense(t, 0., t * math.pi / 2, [2., 2.])
    sense(4., 0., see=True)
    sense(5., 0., see=True, fresh=False)
    assert not slam.known.any()
    sense(6., 0., see=True)
    slam.p[:, 0, 0] += 0.4 ** 2
    for t in range(30, 34):
        sense(t, 1., echo=[2., 2.], see=True)
    for q in range(2):
        ((time, modes),) = slam.hypotheses(q)
        assert time == 33 and [m.mark for m in modes] == [0, None] and modes[0].pairs == 1
        assert modes[0].position[0] < 0.2 and modes[1].position[0] == 1.
    assert slam.known.sum() == 2 and np.all(slam.jump == 0.)
    weights = [m.weight for m in modes]
    sense(34., 1., echo=[2., 1.], see=True)
    for q in range(2):
        np.testing.assert_allclose([m.weight for m in slam.hypotheses(q)[0][1]], weights)
    for t in range(1, 4):
        angle = t * math.pi / 2
        sense(34. + t, 1., angle, [2., 2. - math.cos(angle)])
    out = sense(38., 1., echo=[2., 1.], see=True)
    assert out["which"].tolist() == [0, 1]
    assert out["pos"][0, 0] < 0.2 and out["pos"][1, 0] == 1.
    assert slam.known.sum(axis=1).tolist() == [1, 2] and not slam.hypotheses(0) and not slam.hypotheses(1)


def test_one_frame_cannot_confirm_itself_or_revive_an_expired_hypothesis():
    slam = mat_slam.MatSlam(1, 2, belief=True, confirm=1)
    memory = SimpleNamespace(food=np.zeros((1, 2, 3)), known=np.zeros((1, 2), bool))
    slam(reading(0., [0., 0.], 0., distance=1.), memory)
    slam.p[0, 0, 0] += 0.4 ** 2
    o = reading(1., [1., 0.], 0., distance=1.)
    out = slam(dict(o, mat_which=[4], mat_bearing=[0.], mat_distance=[1.]), memory)
    assert out["which"][0] == out["mat_which"][0] == -1
    assert len(slam.hypotheses(0)) == 1 and slam.pending(0)[0][0] == 1
    slam(reading(2 + mat_slam.EXPIRE, [1., 0.], 0.), memory)
    assert not slam.hypotheses(0) and slam.known.sum() == 1


def test_map_exposes_same_alternatives_with_permuted_ids_and_different_hidden_truth(monkeypatch):
    monkeypatch.setattr(memory_map, "MAT_SLAM", True)
    monkeypatch.setenv("SPIDER_MAT_BELIEF", "1")
    memory = memory_map.MemoryMap(2)

    def look(t, x):
        o = reading(t, [[x, 0.]] * 2, 0., distance=1.)
        o.update(which=[12 - t, t], truth=dict(pos=[[0., 0.], [x, 0.]]), charging=[1., 0.])
        return memory.prepare(o)

    look(0, 0.)
    look(1, 0.)
    slam = memory.mat_slam
    slam.p[:, 0, 0] += 0.4 ** 2
    for t in (2, 3):
        assert look(t, 1.)["which"].tolist() == [-1, -1]
        np.testing.assert_array_equal(memory.pos, [[1., 0.]] * 2)
        a, b = [slam.hypotheses(q)[0][1] for q in range(2)]
        assert len(a) == len(b) == 2
        for left, right in zip(a, b, strict=True):
            for x, y in zip(left, right, strict=True):
                np.testing.assert_array_equal(x, y)
