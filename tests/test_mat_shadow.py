import math

import numpy as np
import pytest

from robot import mat_shadow as shadow, return_scan


def test_nearby_revisits_get_one_vote_without_chaining_or_splitting_at_pi():
    lens = np.array([[0., 0.], [.04, 0.], [.08, 0.], [0., 0.]])
    yaw = np.radians([179., -179., 179., 160.])
    np.testing.assert_array_equal(shadow.group_weights(lens, yaw), [.5, .5, 1., 1.])


def test_a_different_lens_can_clear_the_same_upright_but_looking_away_cannot():
    lens = np.array([[.1, 0.], [.1, .15], [.1, .15]])
    aperture, visible = shadow.visibility(np.zeros(2), np.array([[1.2, 0.]]), lens, np.array([0., 0., math.pi]))
    assert aperture.tolist() == [[True, True, False]]
    assert visible[0, 22].tolist() == [False, True, False]
    assert not visible[..., -1].any()


def test_only_a_missing_report_inside_the_lens_supports_an_obstruction():
    def cue(seen, axis=0., distance=1.2):
        return shadow.evidence(np.zeros((1 + return_scan.RATE * len(seen), 4)), seen, axis, distance)

    miss = cue([0])
    repeat = cue([0] * 8)
    assert miss["grouped"] > 0. > cue([1])["grouped"]
    assert repeat["grouped"] == pytest.approx(miss["grouped"])
    assert repeat["raw"] > repeat["grouped"]
    for row in (cue([0], math.pi), cue([0], distance=.4), cue([0], distance=2.6)):
        assert abs(row["grouped"]) < 1e-12
        assert shadow.switches(row)["distinct"] == shadow.switches(row)["aperture"] == "lanepair"
        assert shadow.switches(row)["count"] == "loosepair"


def test_reprojection_uses_the_poll_before_the_command_not_the_later_heading():
    samples = np.zeros((return_scan.RATE + 1, 4))
    samples[-1, 2] = math.pi
    assert shadow.evidence(samples, [0], 0., 1.2)["facing"] == 1
    samples[-2, 2] = math.pi
    assert shadow.evidence(samples, [0], 0., 1.2)["facing"] == 0
    with pytest.raises(ValueError):
        shadow.evidence(samples[:-1], [0], 0., 1.2)
