from functools import partial

import numpy as np
import pytest

from robot import return_body, return_scan, return_walk, speed_loop_report as report, speed_loop_trial as trial
from spider import belief_step, world2d


def test_each_echo_scales_the_original_demand_and_odometry_takes_the_cut(monkeypatch):
    class Teacher:
        memory = None
        previous = np.zeros((1, 3))
        command = np.array([[.2, 1., -.1, 0.]])

        def __call__(self, observation):
            return self.command

    monkeypatch.setattr(belief_step, "confirmed", lambda memory: (np.array([[1., 0.]]), None))
    monkeypatch.setattr(return_scan, "clock", lambda seed, seconds: (np.ones(6, bool), np.zeros(6)))
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    body = return_body.Body(room, seconds=1)
    echoes = iter([.378, world2d.SONAR_MAX, .24])
    room.sound = lambda body, tick: next(echoes)
    room.outside = lambda xy: False
    first = dict(heading=[0.], battery=np.array([.6]), reading=[.378], alive=np.array([True]),
                 seen=[True], bearing=[0.], distance=[1.], walls=np.ones((1, 7)))
    stop, _, track = return_walk.drive(lambda n: Teacher(), room, body, "stock", first=first,
                                       regulate=partial(trial.regulate, "fixed"))
    assert stop == "near"
    demand = Teacher.command[0, :3]
    expected = np.array([.5, .5, 1.])[:, None] * demand
    np.testing.assert_array_equal(track["action"][:, :3], np.repeat(expected, 5, axis=0))
    pose = return_walk.live_brain.Pose()
    for command, sample in zip(expected, track["signal"][1:], strict=True):
        pose.walked(command, pose.heading, sample[2], .2)
        np.testing.assert_allclose(sample[:2], pose.pos)


def test_a_final_partial_interval_counts_but_a_reading_after_the_last_step_does_not():
    ref = dict(action=np.tile([0., .5, 0., 0.], (11, 1)), signal=np.zeros((3, 6)))
    ref["signal"][:, 3] = [1., .4, .35]
    assert trial.first_cut("fixed", ref) == trial.first_cut("long", ref) == 1
    assert trial.first_cut("sent", ref) == 2
    ref["action"] = ref["action"][:10]
    assert trial.first_cut("sent", ref) is None


def test_timing_counts_a_half_second_but_not_a_simultaneous_cut_or_a_late_rescue():
    base = dict(touch="1", first_s="1.1", seconds="2")
    assert report.timing(dict(sample="3"), base, dict(touch="0"))["early"]
    same = dict(base, first_s=".6")
    assert not report.timing(dict(sample="3"), same, base)["before"]
    assert report.timing(dict(sample=""), same, base)["no_cut"]
    with pytest.raises(ValueError, match="before any command"):
        report.timing(dict(sample="4"), same, dict(touch="0"))


def test_fleeting_loads_and_forced_stops_are_not_voluntary_landings(monkeypatch):
    monkeypatch.setattr(report, "ARMS", ("sent",))
    groups, contacts = [], {}
    for seed, (steps, stop, load) in enumerate([([1, 0, 0], "rest", 0.), ([0, 1, 0], "rest", 0.),
                                               ([0, 1, 1], "near", 1.)]):
        row = dict(seed=seed, condition="ordinary", layout="patch", arm="sent", stop=stop, loaded=load, touch=0)
        groups.append(dict(sent=row))
        contacts["ordinary", "patch", seed, "sent"] = report.leg_report.belly_contacts(row, steps, 1)
    counts, = report.loads({("ordinary", "patch"): groups}, contacts)
    assert counts["any_load"] == 3 and counts["lowering"] == 2
    assert counts["requested"] == counts["held"] == 1
