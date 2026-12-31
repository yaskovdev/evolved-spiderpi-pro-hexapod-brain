import numpy as np
import pytest


def test_stale_and_stamped_pairs_keep_the_same_ranges_and_camera_poses():
    from robot import echo_pose
    from spider import world2d

    raw = np.arange(40, dtype=float).reshape(10, 4) / 100
    raw[8, 3] = world2d.SONAR_MAX
    for cell in echo_pose.CELLS:
        buffer = echo_pose.Buffer(cell)
        for i, sample in enumerate(raw):
            buffer.append(sample)
            assert len(buffer) == (i + 1) // 5 * 5
        scan = np.array(buffer)
        np.testing.assert_array_equal(scan[4::5, :3], raw[4::5, :3])
        if cell == "batch":
            np.testing.assert_array_equal(scan[:, :3], np.repeat(raw[4::5, :3], 5, axis=0))
        else:
            np.testing.assert_array_equal(scan[:, :3], raw[:, :3])
        ranges = scan[:, 3]
        if cell in ("all", "batch"):
            np.testing.assert_array_equal(ranges, raw[:, 3])
        elif cell == "last":
            np.testing.assert_array_equal(ranges[ranges < world2d.SONAR_MAX], raw[4::5, 3])
        else:
            assert np.flatnonzero(ranges < world2d.SONAR_MAX).tolist() == [3 if cell == "prior" else 4]
            assert ranges.min() == raw[3, 3]


def test_audit_rejects_a_swapped_read_and_keeps_the_real_echo_for_stopping():
    from robot import echo_pose, echo_pose_audit

    signals = np.arange(66, dtype=float).reshape(11, 6) / 100
    action = np.zeros((50, 4))
    action[25:, 3] = 1.
    trace = dict(signal=signals.copy(), action=action)
    saved = echo_pose.deliver(signals[6:, :4], "snapshot")
    view = echo_pose_audit.delivered("snapshot", trace, saved)
    np.testing.assert_array_equal(trace["signal"], signals)
    np.testing.assert_array_equal(view["signal"][:6], signals[:6])
    assert view["signal"][10, 3] == signals[9, 3]
    saved[-1, 3] = signals[10, 3]
    with pytest.raises(AssertionError):
        echo_pose_audit.delivered("snapshot", trace, saved)


def test_a_different_second_offset_need_not_change_actual_motion():
    from robot import echo_pose_audit

    row = dict(arm="rank", bend="0.24", choice="taper+24", goal="1", mark_tick="25", stop="near")
    track = dict(action=np.zeros((180, 4)), q=np.zeros((281, 30)), touch=np.zeros(5600), belly=np.zeros(5600),
                 signal=np.zeros((37, 6)), decision=np.empty((0, 18)))
    held = dict(row, choice="hold+24")
    assert echo_pose_audit.compare(row, held, track, track) == dict(goal=0, path=1, tick=None)
    other = dict(track, action=track["action"].copy())
    other["action"][149:, 1] = .25
    with pytest.raises(ValueError, match="before"):
        echo_pose_audit.compare(row, held, track, other)
