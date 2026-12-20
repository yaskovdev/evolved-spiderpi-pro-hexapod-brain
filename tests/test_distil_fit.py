import argparse

import numpy as np
import pytest

from spider import distil, distil_fit


def test_distil_fit_runs_the_pupil_as_distils_fit_does():
    rng = np.random.default_rng(3)
    inputs, hidden, outputs = 5, 4, 4
    params = rng.normal(0, 0.8, hidden * (inputs + hidden) + outputs * (hidden + 1)).astype(np.float32)
    x = rng.normal(0, 1, (3, 20, inputs)).astype(np.float32)
    m = rng.random((3, 20)) < 0.8
    out = distil_fit.commands(params, x, inputs, hidden, outputs)
    y = (out + rng.normal(0, 0.08, out.shape)).astype(np.float32)
    h = np.zeros((3, 20, hidden), dtype=np.float32)
    _, close = distil.fit(params, [(x, h, y, m)], inputs, argparse.Namespace(hidden=hidden, sleep=1))
    assert 0 < close < 1
    assert (np.abs(out - y).max(-1) < 0.1)[m].mean() == pytest.approx(close)


def test_distil_fit_tells_getting_up_from_lying_on_by_what_the_robot_is_doing(capsys):
    # One robot, five decisions; inputs: asleep, charging. Teacher's and pupil's fourth outputs: sleep above 0.
    x = np.array([[[0, 0], [0, 0], [1, 1], [1, 0], [1, 0]]], dtype=np.float32)
    y = np.zeros((1, 5, 4), dtype=np.float32)
    y[0, :, 3] = [-1, 1, 1, 1, -1]
    out = y.copy()
    out[0, 1, 3] = -1
    out[0, 3, 3] = -1
    out[0, 4, 3] = 1
    distil_fit.report("pupil", x, y, np.ones((1, 5), bool), out, 0)
    awake, charging, not_charging, after, before = capsys.readouterr().out.splitlines()
    assert "40.0% of decisions" in awake and "none where it sleeps 0.500, sleeps where it does not 0.000" in awake
    assert "20.0% of decisions: within 0.1 1.000, sleep as the teacher 1.000" in charging
    assert "within 0.1 0.000, sleep as the teacher 0.000, none where it sleeps 0.500, sleeps where it does not 0.500" \
        in not_charging
    # Both asleep and not charging decisions come after the charge: the split puts them all there.
    assert after.split("after a charge")[1].strip() == not_charging.split("asleep, not charging")[1].strip()
    assert "0.0% of decisions" in before


def test_distil_fit_rebuilds_the_charge_since_lying_down_as_the_teacher_keeps_it():
    # The waiting teacher's state[9] (fast_reflex.teach): set by a charge asleep, kept while it lies on, reset as it
    # gets up; a robot that lies down again has not been charged till a charge comes.
    asleep = np.array([[0, 1, 1, 1, 1, 0, 1, 1]], bool)
    charging = np.array([[0, 0, 1, 0, 0, 0, 0, 1]], bool)
    assert distil_fit.since(asleep, charging).astype(int).tolist() == [[0, 0, 1, 1, 1, 0, 0, 1]]
