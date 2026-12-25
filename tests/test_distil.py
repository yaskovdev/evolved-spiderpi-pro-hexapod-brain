import argparse

import numpy as np
import torch

from spider import distil, planner2d, world2d


def test_distil_leaves_the_motion_untaught_only_where_the_awake_robot_lies_down():
    # The inputs up to the asleep sense (planner2d's, without the near-plate senses) and it; the teacher's fourth
    # command lies down above 0. The output weights' motion rows move only if some decision teaches the motion.
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(5)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=3, batch=8,
                              near_plate=False, forgetting=False, skip_lying_motion=True)

    def motion_rows(asleep, lies):
        x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
        x[..., at_sleep] = asleep
        y = np.full((4, 10, 4), 0.9, np.float32)
        y[..., 3] = 1 if lies else -1
        data = [(x, np.zeros((4, 10, hidden), np.float32), y, np.ones((4, 10), bool))]
        return distil.unpack(distil.train(params, data, inputs, args), inputs, hidden, 4)[1][:3]

    before = distil.unpack(params, inputs, hidden, 4)[1][:3]
    assert np.array_equal(motion_rows(0, True), before)
    assert not np.allclose(motion_rows(1, True), before)
    assert not np.allclose(motion_rows(0, False), before)
    args.skip_lying_motion = False
    assert not np.allclose(motion_rows(0, True), before)


def test_distil_leaves_the_motion_untaught_where_the_robot_senses_itself_asleep_but_as_it_gets_up():
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(6)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=3, batch=8,
                              near_plate=False, forgetting=False, skip_asleep_motion=True)

    def motion_rows(asleep, weighed=True):
        x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
        x[..., at_sleep] = asleep
        data = [(x, np.zeros((4, 10, hidden), np.float32), np.full((4, 10, 4), 0.9, np.float32),
                 np.broadcast_to(weighed, (4, 10)).copy())]
        return distil.unpack(distil.train(params, data, inputs, args), inputs, hidden, 4)[1][:3]

    before = distil.unpack(params, inputs, hidden, 4)[1][:3]
    assert np.array_equal(motion_rows(1), before)
    # The last decision getting up (the next one senses it awake, not weighed here itself) moves the robot: taught.
    rising = np.r_[np.ones(9), 0]
    assert not np.allclose(motion_rows(rising, rising > 0), before)
    args.skip_asleep_motion = False
    assert not np.allclose(motion_rows(1), before)


def test_distil_leaves_the_sleep_untaught_only_at_the_decisions_of_getting_up():
    # Getting up, the robot senses itself asleep for two decisions (forage2d's WAKE), its wish to lie not obeyed: with
    # --skip-rising-sleep the teacher's sleep there teaches nothing; its call to get up before them does, and so does
    # the sleep of a robot that dies lying.
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(8)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=3, batch=8,
                              near_plate=False, forgetting=False, skip_rising_sleep=True)
    x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
    # It lies till decision 5, calls to get up there, gets up at 6 and 7 and senses itself awake from 8.
    x[..., at_sleep] = np.r_[np.ones(8), 0, 0]
    y = rng.uniform(-1, 1, (4, 10, 4)).astype(np.float32)
    alive = np.ones((4, 10), bool)

    def trained(flip, counted=alive):
        flipped = y.copy()
        flipped[:, flip, 3] *= -1
        torch.manual_seed(0)
        return distil.train(params, [(x, np.zeros((4, 10, hidden), np.float32), flipped, counted)], inputs, args)

    assert np.array_equal(trained([6, 7]), trained([]))
    assert not np.array_equal(trained([5]), trained([]))
    dead = alive.copy()
    dead[:, 8:] = False
    assert not np.array_equal(trained([6, 7], dead), trained([], dead))
    args.skip_rising_sleep = False
    assert not np.array_equal(trained([6, 7]), trained([]))


def test_distil_weighs_the_awake_decisions_by_the_lit_plate_by_dock_weight():
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(7)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=20, batch=8,
                              near_plate=False, forgetting=False)

    def episodes(metres, target):
        x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
        x[..., at_sleep], x[..., 8], x[..., 9] = 0, 1, metres / 4
        return x, np.zeros((4, 10, hidden), np.float32), np.full((4, 10, 4), target, np.float32), np.ones((4, 10), bool)

    def trained(weight, data):
        torch.manual_seed(0)
        args.dock_weight = weight
        return distil.train(params, data, inputs, args)

    far, near = episodes(2.0, -0.9), episodes(0.2, 0.9)
    assert np.array_equal(trained(10.0, [far]), trained(1.0, [far]))
    # The fit's loss is a weighted mean: weighing every decision alike changes nothing.
    assert np.array_equal(trained(2.0, [near]), trained(1.0, [near]))
    args.dock_weight = 1.0
    assert (distil.fit(trained(10.0, [far, near]), [near], inputs, args)[0] <
            distil.fit(trained(1.0, [far, near]), [near], inputs, args)[0])


def test_distil_weighs_the_awake_decisions_at_a_wall_by_wall_weight():
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(9)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=20, batch=8,
                              near_plate=False, forgetting=False)

    def episodes(echo, danger, target, asleep=0):
        x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
        x[..., at_sleep], x[..., 8] = asleep, 0
        x[..., 1], x[..., 13:17] = echo / world2d.SONAR_MAX, danger
        return x, np.zeros((4, 10, hidden), np.float32), np.full((4, 10, 4), target, np.float32), np.ones((4, 10), bool)

    def trained(weight, data):
        torch.manual_seed(0)
        args.wall_weight = weight
        return distil.train(params, data, inputs, args)

    open_, echo, mapped = episodes(2.0, 0.0, -0.9), episodes(0.2, 0.0, 0.9), episodes(2.0, 0.5, 0.9)
    lying = episodes(0.2, 0.5, 0.9, asleep=1)
    assert np.array_equal(trained(10.0, [open_, lying]), trained(1.0, [open_, lying]))
    for wall in (echo, mapped):
        args.wall_weight = 1.0
        assert (distil.fit(trained(10.0, [open_, wall]), [wall], inputs, args)[0] <
                distil.fit(trained(1.0, [open_, wall]), [wall], inputs, args)[0])


def test_the_fused_rnn_gives_the_loops_loss_and_gradients():
    # Issue 61: torch's tanh RNN over the whole window in one call is the decision-by-decision loop but for float
    # rounding, the windows' starting hidden states, the untaught commands and the weights included.
    rng = np.random.default_rng(3)
    inputs, hidden, outputs, windows, window = 7, 5, 4, 6, 9
    x = torch.tensor(rng.normal(0, 1, (windows, window, inputs)).astype(np.float32))
    h = torch.tensor(rng.normal(0, 0.5, (windows, hidden)).astype(np.float32))
    y = torch.tensor(rng.uniform(-1, 1, (windows, window, outputs)).astype(np.float32))
    m = torch.tensor(rng.uniform(0, 3, (windows, window)).astype(np.float32))
    taught = torch.tensor((rng.random((windows, window, outputs)) < 0.7).astype(np.float32))
    weights = (rng.normal(0, 0.5, (hidden, inputs + hidden)).astype(np.float32),
               rng.normal(0, 0.5, (outputs, hidden + 1)).astype(np.float32))

    def loss_and_gradients(fused):
        w_in, w_out = (torch.tensor(w, requires_grad=True) for w in weights)
        loss = distil.window_loss(w_in, w_out, x, h, y, m, taught, fused)
        loss.backward()
        return loss.item(), w_in.grad.numpy(), w_out.grad.numpy()

    loop, fused = loss_and_gradients(False), loss_and_gradients(True)
    assert np.isclose(fused[0], loop[0], rtol=1e-6)
    for a, b in zip(fused[1:], loop[1:]):
        assert np.allclose(a, b, rtol=1e-5, atol=1e-6) and np.abs(b).max() > 0.01
