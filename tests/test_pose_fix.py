import math

import numpy as np

from spider import forage2d
from spider import pose_fix
from spider.pose_fix import PoseFix


def test_the_walls_turn_a_heading_told_wrong_back_to_their_axis_and_the_steps_with_it():
    # Experiment 217: a robot faces a wall along y, 1.2 m ahead, truly at headings 0 and 0.3 rad; it is told headings
    # 10 degrees more, walking on the spot (its told position creeps 1 um a decision). Ray k meets the wall at
    # 1.2 / cos(heading + angle k).
    true = np.array([0.0, 0.3])
    told = true + math.radians(10)
    fix = PoseFix(2)
    walls = 1.2 / np.cos(true[:, None] + forage2d.WALL_ANGLES[None])
    for t in range(600):
        out = fix(dict(time=float(t), pos=np.full((2, 2), 1e-6 * t), heading=told, walls=walls, pan=np.zeros(2)))
    assert np.allclose(out["heading"], true, atol=math.radians(0.5))
    # A step of 1 m along the told heading is a step along the true one.
    out = fix(dict(time=600.0, pos=1e-6 * 599 + np.stack([np.cos(told), np.sin(told)], 1), heading=told, walls=walls,
                   pan=np.zeros(2)))
    assert np.allclose(out["pos"] - 1e-6 * 599, np.stack([np.cos(true), np.sin(true)], 1), atol=0.01)


def test_a_robot_standing_still_keeps_the_heading_it_is_told():
    # Standing (lying on a plate) it sees one view, with one error, over and over: the fix must not turn it round it
    # (exp217: the told heading wandered 100 degrees an hour standing, and the robots died).
    told = np.array([0.0])
    walls = 1.2 / np.cos(math.radians(10) + forage2d.WALL_ANGLES[None])
    fix = PoseFix(1)
    for t in range(400):
        out = fix(dict(time=float(t), pos=np.zeros((1, 2)), heading=told, walls=walls, pan=np.zeros(1)))
    assert out["heading"][0] == told[0] and fix.bias[0] == 0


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


def test_a_robot_that_starts_to_charge_is_put_on_the_mark_of_the_plate_it_knows_there():
    # Its memory holds plates at (1, 0) and (3, 0); told it is at (1.4, 0.3) as it starts to charge, it is on the first.
    class Brain:
        food = np.array([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        known = np.array([[True, True, False]])

    for anchor, expected in ((True, [1.0, 0.0]), (False, [1.4, 0.3])):
        fix = PoseFix(1, anchor=anchor)
        fix(dict(time=0.0, pos=np.array([[1.4, 0.3]]), heading=np.zeros(1), charging=np.zeros(1)), Brain)
        out = fix(dict(time=1.0, pos=np.array([[1.4, 0.3]]), heading=np.zeros(1), charging=np.ones(1)), Brain)
        assert np.allclose(out["pos"], [expected])
    pose_fix.ANCHOR_GAIN = 0.25
    try:
        fix = PoseFix(1, anchor=True)
        fix(dict(time=0.0, pos=np.array([[1.4, 0.3]]), heading=np.zeros(1), charging=np.zeros(1)), Brain)
        out = fix(dict(time=1.0, pos=np.array([[1.4, 0.3]]), heading=np.zeros(1), charging=np.ones(1)), Brain)
        assert np.allclose(out["pos"], [[1.3, 0.225]])
    finally:
        pose_fix.ANCHOR_GAIN = 1.0


def test_the_kalman_fix_turns_less_by_the_walls_errors_and_the_control_turns_not_at_all():
    # A robot walking on the spot, told its true heading 0, before a wall 1.2 m ahead that the camera sees slanted by
    # 8 degrees (sd), a new slant every 20 decisions (exp217: the camera's errors by place). The plain fix turns the
    # heading by each cloud's slant; the Kalman filter's shares shrink as the readings pile up; the control mends nothing.
    slants = np.radians(8.0) * np.random.default_rng(3).normal(size=150)
    errors = {}
    for mode in ("plain", "kalman", "still"):
        fix = PoseFix(1, kalman=mode == "kalman", still=mode == "still")
        seen = []
        for t in range(3000):
            walls = 1.2 * math.cos(slants[t // 20]) / np.cos(slants[t // 20] + forage2d.WALL_ANGLES[None])
            out = fix(dict(time=float(t), pos=np.array([[1e-6 * t, 0.0]]), heading=np.zeros(1), walls=walls,
                           pan=np.zeros(1)))
            seen.append(abs(out["heading"][0]))
        errors[mode] = np.degrees(np.mean(seen[1500:]))
    assert errors["still"] == 0
    assert errors["kalman"] < 0.7 * errors["plain"]


def test_the_kinds_fix_learns_a_bias_for_each_kind_of_walking():
    # Experiment 224: a robot on the spot before a wall 1.2 m ahead, told its heading drifting 0.1 degrees a decision
    # while it turns left and -0.2 while it turns right (the Gyro session), 100 decisions each in turn. The filter with a
    # bias for each kind (by the brain's last command) learns both and holds the heading; the one-bias filter cannot.
    class Brain:
        command = None

    true = np.zeros(1)
    walls = 1.2 / np.cos(true[:, None] + forage2d.WALL_ANGLES[None])
    drift = (math.radians(0.1), math.radians(-0.2))
    errors, fixes = {}, {}
    for kinds in (True, False):
        fix, told, seen = PoseFix(1, kalman=True, kinds=kinds), 0.0, []
        Brain.command = None
        for t in range(6000):
            out = fix(dict(time=float(t), pos=np.array([[1e-6 * t, 0.0]]), heading=np.array([told]), walls=walls,
                           pan=np.zeros(1)), Brain)
            kind = t // 100 % 2
            Brain.command = np.array([[1.0 if kind == 0 else -1.0, 0.0, 0.0]])
            told += drift[kind]
            seen.append(abs(out["heading"][0]))
        errors[kinds], fixes[kinds] = np.degrees(np.mean(seen[3000:])), fix
    assert np.allclose(fixes[True].biases[0, :2], drift, atol=0.1 * drift[0])
    assert errors[True] < 0.5 * errors[False]


def test_the_widened_gate_reads_a_heading_the_filter_knows_it_may_have_lost(monkeypatch):
    # Experiment 224: told a heading 30 degrees off at the start (beyond GATE) with a prior that allows it, the filter
    # with the gate widened to 3 times its spread reads the walls and turns back; with GATE alone it never reads them.
    from spider import pose_fix
    monkeypatch.setattr(pose_fix, "BIAS_PRIOR", math.radians(0.2))
    walls = 1.2 / np.cos(forage2d.WALL_ANGLES[None])
    told = np.array([math.radians(30)])
    for sigmas, near in ((3.0, True), (0.0, False)):
        monkeypatch.setattr(pose_fix, "GATE_SIGMAS", sigmas)
        fix = PoseFix(1, kalman=True)
        fix.p[0, 0, 0] = math.radians(30) ** 2
        for t in range(600):
            out = fix(dict(time=float(t), pos=np.array([[1e-6 * t, 0.0]]), heading=told, walls=walls, pan=np.zeros(1)))
        assert (abs(out["heading"][0]) < math.radians(3)) == near


def test_the_scale_fix_learns_the_gyros_turn_scale():
    # Experiment 228: a robot turning on the spot in a square room, a degree a decision, 300 decisions left and 300
    # right in turn, its gyro reading turns 2 % short. The filter with the turn scale learns it and holds the heading;
    # f4's bias cannot follow a drift that turns back with the turns (at a steady rate the two are one).
    errors, fixes = {}, {}
    for scale in (True, False):
        fix, seen = PoseFix(1, kalman=not scale, scale=scale), []
        for t in range(6000):
            true = math.radians(300 - abs(t % 600 - 300))
            rays = true + forage2d.WALL_ANGLES[None]
            walls = 1.2 / np.maximum(np.abs(np.cos(rays)), np.abs(np.sin(rays)))
            out = fix(dict(time=float(t), pos=np.array([[1e-6 * t, 0.0]]), heading=np.array([0.98 * true]),
                           walls=walls, pan=np.zeros(1)))
            seen.append(abs((out["heading"][0] - true + math.pi / 4) % (math.pi / 2) - math.pi / 4))
        errors[scale], fixes[scale] = np.degrees(np.mean(seen[3000:])), fix
    assert abs(fixes[True].turn_scale[0] + 0.02 / 0.98) < 0.004
    assert errors[True] < 0.5 * errors[False]
