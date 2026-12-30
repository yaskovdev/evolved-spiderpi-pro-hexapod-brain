import numpy as np

from robot import echo_poses, echo_room


def test_both_box_faces_match_the_cast_from_the_moving_sonar_not_the_body():
    room = echo_room.Scene(.002, np.array([.6, -1.5]))
    for box in room.boxes:
        normal = box.axes[:, 1]
        face = box.centre - normal * box.half[1]
        pose = np.r_[face - .515 * normal, np.degrees(np.arctan2(normal[1], normal[0]))]
        np.testing.assert_allclose(room.echo(pose), .4)
        assert room.gaps(pose, .4)["box"] < 1e-10


def test_a_thin_leg_is_possible_between_the_edge_of_the_ray_fan_and_the_arc():
    room = echo_room.Scene(.002, np.array([.6, -1.5]))
    a = np.radians(-76.)
    sensor = room.legs[-1] - .50 * np.array([np.cos(a), np.sin(a)])
    pose = np.r_[sensor + [0., .115], -90.]
    assert room.echo(pose) > 1.
    gaps = room.gaps(pose, .49)
    assert gaps["leg"] == gaps["outside"] == 0.
    assert gaps["disc"] > echo_room.TOL


def test_a_disc_is_not_a_ray_obstacle_or_a_reason_to_call_a_short_return_unexplained():
    room = echo_room.Scene(.002, np.array([.6, -1.5]))
    pose = np.array([1.10, -1.50, 180.])
    assert room.echo(pose) > 1.
    assert echo_poses.sources(room.gaps(pose, .35)) == dict(upright=False, disc=True, outside=False, any=True)


def test_shift_has_exp309_sign_and_a_lost_tag_is_not_interpolated():
    tr = np.array([[.85, 1., 2., 90.], [1.10, 3., 4., 90.], [2.10, 4., 5., 91.]])
    np.testing.assert_array_equal(echo_poses.nearest(tr, 1., .1)[1], tr[0, 1:])
    np.testing.assert_array_equal(echo_poses.nearest(tr, 1., -.1)[1], tr[1, 1:])
    assert echo_poses.nearest(tr, 1.6, 0.)[1] is None


def test_unexplained_requires_complete_coverage_and_no_match_at_any_alignment():
    rows = [dict(walk="a1", tick=5, time=.2, echo=.4, first=1, shift=shift, height=height, timed=1,
                 leg=.18, disc=.16, box=.09, outside=.1)
            for shift in echo_poses.motion_replay.SHIFTS for height in echo_poses.HEIGHTS]
    assert next(echo_poses.across(rows))["unexplained"]
    rows[-1]["timed"] = 0
    assert not next(echo_poses.across(rows))["unexplained"]
    rows[-1].update(timed=1, box=.08)
    result = next(echo_poses.across(rows))
    assert not result["unexplained"] and result["upright"] == 1
