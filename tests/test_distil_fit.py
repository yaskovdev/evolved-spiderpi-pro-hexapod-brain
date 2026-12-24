import argparse

import numpy as np
import pytest

from spider import distil, distil_fit, world2d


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


def test_distil_fit_counts_the_lying_down_and_getting_up_as_events():
    # One robot, fifteen decisions, the pupil driving. Inputs as fast_reflex.teach reads them: battery (2), a lit plate
    # known (8), its distance / 4 (9); asleep (also while getting up, two decisions after asking to) and charging at 10
    # and 11.
    asleep = [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0]
    charging = [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    food = [1] * 9 + [0] + [1] * 5
    dist = [0.05] * 9 + [1.0] + [0.2] * 5
    x = np.zeros((1, 15, 12), dtype=np.float32)
    x[0, :, 2], x[0, :, 8], x[0, :, 9], x[0, :, 10], x[0, :, 11] = 0.5, food, np.array(dist) / 4, asleep, charging
    y, out = np.zeros((1, 15, 4), dtype=np.float32), np.zeros((1, 15, 4), dtype=np.float32)
    # The teacher gets up as the charge stops (3), then waits (4, 5) and lies down to wait at 9; the pupil lies on at 3,
    # gets up at 5 (getting up at 6 and 7, whatever either asks), misses the lie-down at 9, lies down off its plate at
    # 10 and gets up with the teacher at 11 (getting up at 12 and 13).
    y[0, :, 3] = np.where([1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0], 1, -1)
    out[0, :, 3] = np.where([1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0], 1, -1)
    m = np.ones((1, 15), bool)
    assert distil_fit.lying(np.array([asleep], bool), out[..., 3] > 0).astype(int).tolist() == [
        [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0]]
    got = distil_fit.events(x, y, m, out, 10, False, 0.3)
    assert (got["lie-downs"], got["rises"], got["meals"], got["stops"], got["dry"]) == (2, 2, 1, 1, 1)
    assert (got["awake"], got["charging"], got["after"], got["before"], got["getting up"]) == (5, 2, 3, 1, 4)
    # Of the four decisions getting up (6, 7, 12, 13) the teacher calls to lie on at 7 and 13.
    assert got["told to lie getting up"] == 0.5
    assert (got["lie-downs where it stays up"], got["  near its plate"], got["rises where it lies on"]) == (1, 1, 1)
    # Late as the charge stopped, it lay on 2 s from the call; before any charge, it got up with the teacher.
    assert got["rise"] == {"as a charge stops": [(False, 2)], "after a charge, battery at most the wait": [],
                           "after a charge, battery above it": [], "before any charge": [(True, 0)],
                           "as a charge stops, its plate shown": []}
    # With the charging pad wider than the plate shown at the stop (0.05 m), that call is one to step onto the plate it
    # lies on (experiment 210), counted apart.
    padded = distil_fit.events(x, y, m, out, 10, False, 0.3, pad=0.15)["rise"]
    assert (padded["as a charge stops"], padded["as a charge stops, its plate shown"]) == ([], [(False, 2)])
    assert got["lie"] == {"on its plate": [True], "elsewhere": [False]}
    assert got["died"] == 0
    # The call held (--teach-hold-rise) till the pupil asked to get up: it lay on as long, counted alike.
    held = y.copy()
    held[0, 4:6, 3] = -1
    assert distil_fit.events(x, held, m, out, 10, False, 0.3)["rise"]["as a charge stops"] == [(False, 2)]
    # The teacher driving misses none of its own calls; a robot dead after decision 13 died asleep (getting up).
    m[0, 14] = False
    got = distil_fit.events(x, y, m, out, 10, True, 0.3)
    assert all(rose for calls in got["rise"].values() for rose, _ in calls)
    assert all(lay for calls in got["lie"].values() for lay in calls)
    assert (got["died"], got["died asleep"]) == (1, 1)


def test_distil_fit_counts_the_spells_exploring_and_the_plates_they_find():
    # Robot 0 explores at 0-2 and finds a plate (shown at 3), lies at 4, explores at 5-6 and finds none; robot 1
    # explores at 1-3 with no frontier at 3 (the spell ends), then dies at 4.
    x = np.zeros((2, 7, 30))
    at_sleep = 29
    x[..., 17] = 1.0
    x[0, 3, 8] = 1.0
    x[0, 4, at_sleep] = 1.0
    x[1, 0, 8] = 1.0
    x[1, 3, 17] = 0.0
    m = np.ones((2, 7), bool)
    m[1, 4:] = False
    known = np.array([[0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], np.int16)
    got = distil_fit.exploring(x, m, known, at_sleep)
    # Spells: robot 0 at 0-2 (found 1) and 5-6 (none); robot 1 at 1-2 (found none: it knew 1 before it).
    assert got["spells"] == 1.5 and got["seconds"] == pytest.approx(7 / 3 * world2d.DECIDE)
    assert got["found a plate"] == pytest.approx(1 / 3) and got["found"] == 0.5 and got["known"] == 1.0


def test_distil_fit_measures_the_driver_s_stands_near_its_plate_as_spells():
    # Robot 0 stands past its plate (0.12 m, behind) till it dies; robot 1 stands 0.3 m short of it, then walks on, and
    # stands too where no plate is near (1 m off) and where it lies down.
    at_sleep, plate = 13, np.array([1.0, 0.03, 0.0, -1.0, 0.0])  # lit, 0.12 m (dist / 4), bearing behind, facing
    x = np.zeros((2, 6, 14))
    x[..., at_sleep] = -1.0
    x[0, :, 8:13] = plate
    x[1, :, 8:13] = plate
    x[1, :3, 9:12] = (0.075, 0.0, 1.0)  # 0.3 m ahead
    x[1, 3:5, 9] = 0.25
    c = np.zeros((2, 6, 4))
    c[..., 3] = -1.0
    c[1, 2, 1] = 1.0  # walks on
    c[1, 5, 3] = 1.0  # lies down
    m = np.ones((2, 6), bool)
    m[0, 3:] = False
    got = distil_fit.stands(x, c, m, at_sleep)
    assert got == {"past its plate": [(3.0, True)], "elsewhere near it": [(2.0, False)]}
