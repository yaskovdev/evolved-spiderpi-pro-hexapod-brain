import numpy as np
import pytest

from robot import centre_audit, frozen_sweep_trial as transfer, passage_audit, passage_trial as trial
from robot import persistence_report
from spider import landing


def test_a_shift_moves_only_the_far_gap_and_does_not_pin_the_disc():
    for seed in range(transfer.FIRST, transfer.FIRST + transfer.COUNT):
        with pytest.raises(ValueError):
            trial.draw(seed, transfer.layout(seed, False))
        a, posts, mask, ghost = transfer.draw(seed, transfer.layout(seed, False))
        b, changed, hidden, wall = transfer.draw(seed, transfer.layout(seed, True))
        assert a == b and ghost == wall and posts[::2] == changed[::2]
        np.testing.assert_array_equal(mask, hidden)
        shift = np.array(changed)[1::2] - np.array(posts)[1::2]
        np.testing.assert_allclose(shift, [[0., -.18 * np.sign(posts[0][1])]] * 2)
        assert np.min(np.linalg.norm(np.array(changed) - [a["dx"], 0.], axis=1)) > landing.DISC + .025


def test_both_rows_change_direction_without_redrawing_the_entry_or_the_blind_spots():
    for seed in range(trial.FIRST, trial.FIRST + trial.COUNT):
        start, posts, mask, ghost = trial.draw(seed, "ahead-flare")
        for facing in trial.staged_trial.FACING:
            for layout in trial.LAYOUTS:
                other, row, masked, wall = trial.draw(seed, f"{facing}-{layout}")
                np.testing.assert_array_equal(masked, mask)
                assert wall == ghost and row[::2] == posts[::2] and other["dx"] == start["dx"]
                np.testing.assert_array_equal(np.array(row)[:, 0], np.array(posts)[:, 0])
                rotation = (80, -80, 150, -150)[seed % 4] if facing == "away" else 0
                assert other["heading"] == start["heading"] + rotation
                assert .65 <= abs(row[2][1] - row[0][1]) <= .87
                for entry, exit_ in zip(row[::2], row[1::2], strict=True):
                    assert (abs(exit_[1]) > abs(entry[1])) == (layout == "flare")
                    assert entry[1] * exit_[1] > 0 and abs(exit_[1]) >= .15
                assert np.min(np.linalg.norm(np.array(row) - [start["dx"], 0.], axis=1)) > landing.DISC + .025


def test_delay_changes_both_targets_and_the_camera_pose_but_not_the_first_image_or_clock():
    room = trial.scene(trial.FIRST, "view-lag-ordinary", "ahead-flare")
    frames = np.zeros((51, 27))
    frames[:, 3] = 1.
    frames[13, 25] = -.1
    frames[38, :2], frames[38, 25:] = (.1, .2), (.03, -.04)
    frames[38, 3:7] = np.sqrt(.5) * np.array([1., 0., 0., 1.])
    room.sight = lambda t: t
    assert room.capture(0, frames[:26]) == 0
    np.testing.assert_array_equal(room.disc[0], room.initial_disc)
    assert room.capture(1, frames) == 1
    np.testing.assert_allclose(room.body.pos[0], [.1, .2])
    np.testing.assert_allclose(room.body.heading[0], np.pi / 2)
    np.testing.assert_allclose(room.disc[0], room.initial_disc + [.03, -.04])
    np.testing.assert_array_equal(room.body.centres[:, -1], room.disc)
    room.camera_delay = 0
    room.capture(1, frames)
    np.testing.assert_array_equal(room.disc[0], room.initial_disc)
    room.camera_delay = -1
    with pytest.raises(ValueError):
        room.capture(1, frames)


def test_a_first_simulated_detection_is_not_an_extra_recorded_anchor():
    row = dict(seed=trial.FIRST)
    track = dict(decision=np.array([[25., 1., 0., 1.], [50., 1., 0., 1.]]), detection=np.ones((2, 9)))
    a, b = persistence_report.clocks(trial.FIRST)[:2, 2:]
    actual = centre_audit.reconstruct(row, track, model="nearby")
    np.testing.assert_allclose(actual, [a, .9 * a + np.sqrt(.19) * b])


def test_a_changed_wall_sector_can_precede_a_different_command_but_not_the_other_way_round():
    a = dict(q=np.zeros((81, 27)), touch=np.zeros(1600), belly=np.zeros(1600), signal=np.zeros((17, 6)),
             decision=np.zeros((3, 18)), action=np.zeros((80, 4)), initial=np.array([1., 0.]))
    a["decision"][:, 0] = [25., 50., 75.]
    b = {k: v.copy() for k, v in a.items()}
    b["action"][75:, 0] = 1.
    with pytest.raises(ValueError, match="before"):
        passage_audit.prefix(a, b)
    b["decision"][1, 4] = .75
    assert passage_audit.prefix(a, b) == dict(first_read=50, first_action=75, source="walls")
    b["signal"][15, 3] = .25
    with pytest.raises(AssertionError):
        passage_audit.prefix(a, b)


def test_request_and_timeout_at_the_same_instant_are_distinct_decisions():
    a = dict(q=np.zeros((151, 27)), touch=np.zeros(3000), belly=np.zeros(3000), signal=np.zeros((11, 6)),
             decision=np.zeros((2, 18)), action=np.zeros((50, 4)), initial=np.array([1., 0.]))
    a["decision"][:, 0] = [25., 50.]
    b = dict(a, decision=a["decision"].copy())
    b["decision"][-1, [1, -1]] = 1.
    assert passage_audit.prefix(a, b) == dict(first_read=50, first_action=50, source="disc")
