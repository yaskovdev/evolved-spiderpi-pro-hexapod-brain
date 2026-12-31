import numpy as np
import pytest

from robot import leg_reach as reach, reach_audit, reach_report
from spider import model


@pytest.mark.parametrize("blocks", [1, 2])
def test_held_and_interpolated_groups_use_the_right_two_reads(blocks):
    n = blocks * reach.HZ + 2
    pulse = np.arange(n)[:, None] + np.full((n, 18), 500)
    angles = (pulse - reach.B) / reach.K
    reads = reach.readings(angles)
    for i in range(1, n):
        np.testing.assert_array_equal(reads[i, i % 2::2], pulse[i, i % 2::2])
        np.testing.assert_array_equal(reads[i, 1 - i % 2::2], pulse[i - 1, 1 - i % 2::2])
    poses = reach.reconstruct(reads)
    np.testing.assert_allclose(poses["middle"], angles[1:-1], atol=1e-14)
    np.testing.assert_allclose(poses["held"], (reads[1:-1] - reach.B) / reach.K)
    reads[1, 0] += 1
    with pytest.raises(AssertionError):
        reach.reconstruct(reads)


def test_legs_against_native_walls_and_posts_even_with_a_short_projected_link():
    q = np.tile(np.ravel(model.stand_pose()), (3, 1))
    q[1, 1] = np.pi / 2.
    q[2, ::3] += np.linspace(-.4, .4, 6)
    reach_audit.check(q, reach.probes(q))


def test_union_preserves_a_single_tick_touch_and_separates_wide_misses_from_positive_gaps():
    wall = np.full((reach.HZ, len(reach.NORMALS)), .24)
    post = np.full((reach.HZ, len(reach.POSTS)), .03)
    fixed = wall[:1], post[:1]
    wall[1, 2] += .04
    post[3, 2] = 0.
    post[4, 3] = -.01
    post[0, 3] = .01
    post[0, 4] = -.02
    actual = reach.blocks((wall, post))
    row, = reach_report.compare(actual, fixed)
    assert row["short"] == pytest.approx(40.)
    assert row["normal"] == 10
    assert (row["positive"], row["miss"], row["wide"], row["post"]) == (3, 2, 1, 2)
    assert (row["gap"], row["false"]) == (30., 0)
