from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from robot import gait_envelope, stride_model, stride_replay


def test_estimate_keeps_scan_and_execution_but_separates_reverse_and_cross_axis_motion():
    commands = np.array(gait_envelope.COMMANDS)
    turn, forward, side = commands.T
    speed = np.c_[np.where(forward > 0., .2, .12) * forward - .02 * turn, .1 * side + .03 * turn]
    fits = stride_model.fit(commands, speed)
    scan = SimpleNamespace(offset=np.array([np.nan]))
    command = np.array([1., -.5, 0.])

    def replay(name):
        return stride_model.estimate(command, scan=scan, weights=fits[name], speeds=(.2, .16, .08))

    np.testing.assert_array_equal(replay("coupled"), command)
    scan.offset[0] = 0.
    np.testing.assert_allclose(replay("diagonal"), [1., -.375, 0.], atol=1e-14)
    np.testing.assert_allclose(replay("coupled"), [1., -.5, .375], atol=1e-14)
    np.testing.assert_array_equal(command, [1., -.5, 0.])


@pytest.mark.parametrize("depart", [False, True])
def test_estimated_stride_never_reaches_motors_or_changes_earlier_observations(monkeypatch, depart):
    from robot import return_body, return_scan, return_walk, stance_body
    from spider import belief_step, world2d

    class Teacher:
        memory = None
        previous = np.zeros((1, 3))
        command = np.array([[.2, .5, -.1, 0.]])

        def __call__(self, observation):
            return self.command

    monkeypatch.setattr(belief_step, "confirmed", lambda memory: (np.array([[1., 0.]]), None))
    monkeypatch.setattr(return_scan, "clock", lambda seed, seconds: (np.ones(6, bool), np.zeros(6)))
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    room.outside = lambda xy: False
    first = dict(heading=[0.], battery=np.array([.6]), reading=[world2d.SONAR_MAX], alive=np.array([True]),
                 seen=[True], bearing=[0.], distance=[1.], walls=np.ones((1, 7)))

    def run(fitted):
        scan = SimpleNamespace(offset=np.array([np.nan]))
        body = stance_body.Body(room, 1, inset=.02, scan=scan)

        def sound(body, tick):
            if depart and tick == 10:
                scan.offset[0] = 0.
            return .2 if tick == 20 else world2d.SONAR_MAX

        room.sound = sound
        estimate = partial(stride_model.estimate, scan=scan, weights=np.zeros((4, 2)), speeds=return_walk.SPEEDS)
        stop, _, trace = return_walk.drive(lambda n: Teacher(), room, body, "stock", first=first,
                                          estimate=estimate if fitted else None)
        assert stop == "near"
        return trace, body

    old, before = run(False)
    new, after = run(True)
    np.testing.assert_array_equal(before.targets, after.targets)
    np.testing.assert_array_equal(before.frames, after.frames)
    np.testing.assert_array_equal(old["action"], new["action"])
    np.testing.assert_array_equal(old["signal"][:, 2:], new["signal"][:, 2:])
    np.testing.assert_array_equal(old["signal"][:3], new["signal"][:3])
    path = stride_replay.integrate(new["action"], new["signal"], 10 if depart else 20, np.zeros((4, 2)))
    np.testing.assert_allclose(path, new["signal"][:, 0] + 1j * new["signal"][:, 1], atol=1e-14)
    assert bool(new["signal"][-1, 0] < old["signal"][-1, 0]) == depart


def test_fitted_speed_changes_only_after_departure_with_velocity_carried_through():
    from robot import return_walk

    act = np.tile([0., .5, 0., 0.], (50, 1))
    signal = np.zeros((11, 6))
    path = stride_replay.integrate(act, signal, 25, np.zeros((4, 2)))
    old = stride_replay.integrate(act, signal, 25, None)
    np.testing.assert_array_equal(path[:6], old[:6])
    speed = return_walk.SPEEDS[0] * .5 * (1 - .8 ** 10)
    np.testing.assert_allclose(path[6] - path[5], speed * .1 * (.8 + .8**2))
    assert path[-1].real < old[-1].real


def test_travel_excludes_contact_instant_and_lowering_but_keeps_last_clear_step():
    trace = dict(action=np.zeros((100, 4)), touch=np.zeros(4000))
    trace["touch"][2400] = 1
    np.testing.assert_array_equal(stride_replay.samples(dict(disc_tick=""), trace, 25), [50, 75, 100])
    np.testing.assert_array_equal(stride_replay.samples(dict(disc_tick="1500"), trace, 25), [50])
    trace["touch"][1000] = 2
    assert not len(stride_replay.samples(dict(disc_tick="1500"), trace, 25))
