import math

import numpy as np

from spider import forage2d
from spider.pose_fix import PoseFix


def test_the_walls_turn_a_heading_told_wrong_back_to_their_axis_and_the_steps_with_it():
    # Experiment 217: a robot faces a wall along y, 1.2 m ahead, truly at headings 0 and 0.3 rad; it is told headings
    # 10 degrees more. Ray k meets the wall at 1.2 / cos(heading + angle k).
    true = np.array([0.0, 0.3])
    told = true + math.radians(10)
    fix = PoseFix(2)
    walls = 1.2 / np.cos(true[:, None] + forage2d.WALL_ANGLES[None])
    for t in range(200):
        out = fix(dict(time=float(t), pos=np.zeros((2, 2)), heading=told, walls=walls, pan=np.zeros(2)))
    assert np.allclose(out["heading"], true, atol=math.radians(0.5))
    # A step of 1 m along the told heading is a step along the true one.
    out = fix(dict(time=200.0, pos=np.stack([np.cos(told), np.sin(told)], 1), heading=told, walls=walls,
                   pan=np.zeros(2)))
    assert np.allclose(out["pos"], np.stack([np.cos(true), np.sin(true)], 1), atol=0.01)


def test_the_fix_learns_the_gyros_bias_and_holds_a_drifting_heading():
    # A robot walking on the spot (its told position creeps 1 um a decision) before a wall 1.2 m ahead; its told
    # heading drifts 0.08 degrees a decision. The correction alone would trail the drift; the bias estimate takes it.
    true = np.zeros(1)
    walls = 1.2 / np.cos(true[:, None] + forage2d.WALL_ANGLES[None])
    drift = math.radians(0.08)
    fix = PoseFix(1)
    for t in range(4000):
        out = fix(dict(time=float(t), pos=np.array([[1e-6 * t, 0.0]]), heading=true + drift * t, walls=walls,
                       pan=np.zeros(1)))
    assert abs(fix.bias[0] - drift) < 0.1 * drift
    assert abs(out["heading"][0] - true[0]) < math.radians(1)


def test_the_rays_matched_to_the_ends_seen_before_bring_a_position_told_wrong_back():
    # A robot turning on the spot at (0.3, 0.2) in a square room 3 m wide; after 200 decisions its told position jumps
    # by (0.2, -0.15) m and stays off. Matching its rays' ends to its own map of the ends it saw brings it back.
    true = np.array([[0.3, 0.2]])

    def walls(heading):
        a = heading + forage2d.WALL_ANGLES
        c, s = np.cos(a), np.sin(a)
        with np.errstate(divide="ignore"):
            tx = np.where(c > 0, (1.5 - true[0, 0]) / c, (-1.5 - true[0, 0]) / c)
            ty = np.where(s > 0, (1.5 - true[0, 1]) / s, (-1.5 - true[0, 1]) / s)
        return np.minimum(np.minimum(np.abs(tx), np.abs(ty)), forage2d.WALL_REACH)[None]

    for shift, expected in ((True, 0.03), (False, None)):
        fix = PoseFix(1, shift=shift)
        for t in range(600):
            heading = np.array([0.2 * t])
            told = true + (np.array([[0.2, -0.15]]) if t >= 200 else 0)
            out = fix(dict(time=float(t), pos=told, heading=heading, walls=walls(heading[0]), pan=np.zeros(1)))
        off = np.linalg.norm(out["pos"] - true)
        assert off < expected if shift else off > 0.2
