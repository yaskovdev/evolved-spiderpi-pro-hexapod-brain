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
    again = return_scan.clock(308012, 24)
    np.testing.assert_array_equal(mask, again[0])
    np.testing.assert_array_equal(noise, again[1])
