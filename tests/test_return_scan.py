import numpy as np

from robot import return_scan


def evidence(angles, ranges, arm="sweep", distance=1.):
    policy = return_scan.Scan(arm, (.188, .16, .088))
    policy.distance[0] = distance
    policy.axis[0] = np.pi
    policy.buffer = [(0., 0., np.radians(a) - np.pi, r) for a, r in zip(angles, ranges, strict=True)]
    policy.route_points(0, 0., 0.)
    return policy


def test_no_echo_is_a_gap_and_not_an_obstacle_at_the_limit():
    s = evidence(np.linspace(-28., 28., 25), np.full(25, 4.))
    assert s.gap == 56. and not s.intrusion and s.veto()


def test_flank_check_respects_wrapped_headings_and_the_estimated_endpoint():
    angles = np.linspace(-28., 28., 25)
    ranges = np.full(25, 2.)
    ranges[12] = .89
    near = evidence(angles, ranges, distance=.6)
    far = evidence(angles, ranges)
    assert not near.veto() and far.veto() and far.intrusion > .2
    centre = evidence(angles, ranges, "centre")
    assert 0 < centre.used < near.used and centre.gap > near.gap


def test_sample_clock_preserves_a_real_block_and_is_independent_of_the_route():
    mask, noise = return_scan.clock(308012, 24)
    assert len(mask) == len(noise) == 121
    for i in range(0, 100, 25):
        assert np.any(np.all(return_scan.windows() == mask[i:i + 25], axis=1))
    longer = return_scan.clock(308012, 40)
    np.testing.assert_array_equal(mask, longer[0][:len(mask)])
    np.testing.assert_array_equal(noise, longer[1][:len(noise)])
    for i in range(100, 200, 25):
        assert np.any(np.all(return_scan.windows() == longer[0][i:i + 25], axis=1))
    extended = return_scan.clock(308012, 64)
    for old, new in zip(longer, extended, strict=True):
        np.testing.assert_array_equal(old, new[:len(old)])
    for i in range(200, 300, 25):
        assert np.any(np.all(return_scan.windows() == extended[0][i:i + 25], axis=1))
    full = return_scan.clock(308012, 96)
    for old, new in zip(extended, full, strict=True):
        np.testing.assert_array_equal(old, new[:len(old)])
    for i in range(300, 475, 25):
        assert np.any(np.all(return_scan.windows() == full[0][i:i + 25], axis=1))


def test_only_a_conflicted_centre_allows_steering_to_one_side_without_moving_the_mark():
    points = np.array([[1., .1, .3]])
    region = return_scan.Scan("region", (.188, .16, .088))
    region.distance[0] = 1.
    region.axis[0] = np.pi / 2
    mark = np.array([.8, 0.])
    region.intrusion = .02
    region.choose(0, points)
    np.testing.assert_array_equal(region.destination(0, mark, 0.), mark)
    region.intrusion = .18
    region.choose(0, points)
    np.testing.assert_allclose(region.destination(0, mark, np.pi / 2), [.8, -.12])
    np.testing.assert_allclose(region.destination(0, mark, 0.), [.92, 0.], atol=1e-12)
    np.testing.assert_array_equal(mark, [.8, 0.])
    np.testing.assert_allclose(region.distance[0] * np.array([np.cos(region.axis[0]), np.sin(region.axis[0])]),
                               [.12, 1.])


def test_shorter_alone_does_not_win_and_region_includes_the_short_option():
    points = np.array([[1.1, 0., .3]])
    assert return_scan.endpoint(1., points[:0], 8)[0] == 0
    short = return_scan.endpoint(1., points, 1)
    assert short == return_scan.endpoint(1., points, 8)
    assert short[2] == .88


def test_narrowing_preserves_the_shifted_goal_and_the_side_of_the_route():
    for sign in (-1., 1.):
        points = np.array([[.5, .05 * sign, .3], [1., .1 * sign, .3]])
        speeds = (.188, .16, .088)
        region = return_scan.Scan("region", speeds)
        half = return_scan.Bend("half", speeds)
        for scan in (region, half):
            scan.distance[0], scan.intrusion, scan.axis[0] = 1., .18, .73
        bend = region.choose(0, points)
        assert bend * sign < 0.
        assert half.choose(0, points) == .5 * bend
        assert half.goal == region.goal != 0
        for attr in ("shift", "distance", "axis"):
            np.testing.assert_array_equal(getattr(half, attr), getattr(region, attr))
