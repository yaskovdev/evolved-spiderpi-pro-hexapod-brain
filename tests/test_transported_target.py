import numpy as np
import pytest

from robot import transport_audit, transport_trial as trial
from spider import forage2d


def test_reported_age_is_paired_by_clock_not_by_visibility_or_true_offset():
    pairs = np.array([[.001, .009], [.141, .149]])
    early, a = trial.clocks(pairs, 2, "long")
    late, b = trial.clocks(pairs, 2, "zero")
    np.testing.assert_array_equal(a, b)
    assert a[0] == early[0] == late[0] == 0
    np.testing.assert_array_equal(late[1:], np.where(a[1:] == .009, 0, 4))
    np.testing.assert_array_equal(early[1:], late[1:] + 5)


def test_capture_uses_each_exposure_for_both_lens_and_sliding_disc():
    room = trial.scene(trial.passage.FIRST, "view-mid-ordinary", "ahead-flare", delays=np.array([0, 3, 6]))
    frames = np.zeros((76, 27))
    frames[:, 3] = 1.
    frames[:, 0] = frames[:, 26] = np.arange(len(frames)) * .01
    room.sight = lambda t: t
    for i, index in enumerate((25, 47, 69)):
        room.capture(i, frames[:(i + 1) * 25 + 1])
        assert room.body.pos[0, 0] == room.disc[0, 1] == frames[index, 0]


def test_a_blank_updates_the_pose_but_does_not_move_a_previous_sighting_into_it():
    client = trial.Client([0., .1, .1])
    pos = np.zeros(2)
    zero, one = np.zeros(1), np.ones(1)
    np.testing.assert_array_equal(client(0, pos, 0., one, zero, one), [zero, one])
    pos[0] = .4
    np.testing.assert_array_equal(client(1, pos, 0., zero, zero, zero), [zero, zero])
    pos[0] = .5
    bearing, distance = client(2, pos, 0., one, zero, one)
    np.testing.assert_allclose([bearing, distance], [[0.], [.98]])


def test_an_accepted_edge_sighting_survives_rotation_past_the_lens_limit():
    client = trial.Client([0., .15])
    zero, one = np.zeros(1), np.ones(1)
    client(0, np.zeros(2), 0., zero, zero, zero)
    angle = forage2d.FIELD - .01
    bearing, distance = client(1, np.zeros(2), -np.pi / 2, one, np.array([angle]), one)
    old = forage2d.CAMERA_X + np.exp(1j * angle)
    expected = old * np.exp(1j * np.pi / 8) - forage2d.CAMERA_X
    assert bearing[0] > forage2d.FIELD
    assert distance[0] * np.exp(1j * bearing[0]) == pytest.approx(expected)


def test_replay_rejects_a_sighting_moved_with_the_true_age_instead_of_the_reported_age():
    signals = np.zeros((11, 6))
    signals[10, 0] = .1
    decisions = np.array([[25., 0., 0., 0.], [50., 1., 0., .98]])
    track = dict(decision=decisions, signal=signals)
    log = np.array([[0., 0., 0., 0.], [.1, 1., 0., 1.]])
    original = transport_audit.original(track, log, log[:, 0])
    assert original[1, 3] == 1.
    decisions[1, 3] = .97
    with pytest.raises(AssertionError):
        transport_audit.original(track, log, log[:, 0])
