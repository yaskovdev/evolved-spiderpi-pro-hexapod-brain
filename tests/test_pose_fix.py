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
