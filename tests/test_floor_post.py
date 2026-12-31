import numpy as np
import pytest

from robot import floor_post as post, floor_post_audit, floor_post_report as report, leg_reach as reach
from spider import model


def test_phone_wrap_and_lost_fix_exclude_the_same_block_for_all_clocks():
    t = np.arange(-2, 14) / 10
    heading = (179 + t * 5 + 180) % 360 - 180
    track = np.column_stack((t, -t, np.zeros_like(t), heading))
    (_, _, paths), = post.windows(track, 1)
    np.testing.assert_allclose(paths[:, -1, 2], np.radians(4.8))
    np.testing.assert_allclose(np.linalg.norm(paths[:, -1, :2], axis=1), .96)
    assert not list(post.windows(track[t >= 0.], 1))  # only the early alignment needs a negative time
    assert not list(post.windows(track[(t < .3) | (t > .4)], 1))
    with pytest.raises(ValueError):
        list(post.windows(track[::-1], 1))


def test_rotating_the_foot_does_not_rotate_the_floor_or_the_base_displacement():
    poses = np.array([[0., 0., 0.], [.18, -.12, np.pi / 2]])
    shape = np.array([[[[.10, 0.], [.12, 0.]]]]), np.array([.01])
    distances = post.gaps(shape, poses)
    np.testing.assert_allclose(distances[:, 0], [.025, -.035], atol=1e-15)
    boxes = np.array([[[.10, -.01], [.12, .01]]])
    np.testing.assert_allclose(post.parts(boxes, poses)[:, 0], [.035, -.025], atol=1e-15)
    angles = np.tile(np.ravel(model.stand_pose()), (2, 1))
    angles[1, 0] += .4
    floor_post_audit.check(angles, poses, post.gaps(reach.links(angles), poses))


def test_miss_denominator_ignores_initial_overlap_and_twenty_mm_is_not_wide():
    valid = np.array([False, True, True, True, True])
    reference = np.array([-.01, 0., -.01, .02, .03])
    forecast = np.array([.2, .02, .021, 0., .01])
    r = report.score(valid, reference, forecast)
    assert (r["positive"], r["miss"], r["wide"], r["post"]) == (2, 2, 1, 2)
    assert (r["clear"], r["false"], r["blocked"], r["spurious"]) == (2, 1, 2, 3)


def test_walks_have_equal_weight_and_an_absent_class_is_not_a_zero_error():
    rows = []
    for walk, actual, estimate in (("a", [0., 0., 1.], [0., 0., 1.]),
                                   ("b", [0., 1.], [1., 1.]), ("c", [1.], [1.])):
        result = report.score(np.ones(len(actual), bool), np.array(actual), np.array(estimate))
        rows.append(dict(group="approach", walk=walk, clock="held", shift=0., scale=1., method="gait",
                         max_gap=.20, **result))
    _, (summary,) = report.summarize(rows)
    assert (summary["walks"], summary["complete"], summary["positive"]) == (3, 2, 3)
    assert summary["miss_pct"] == 50. and summary["balanced"] == 25.
