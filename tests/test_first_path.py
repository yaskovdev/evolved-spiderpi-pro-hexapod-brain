import math
from types import SimpleNamespace

import numpy as np
import pytest

from robot import first_path as analysis, rank_routes


def test_pass_prefers_a_short_positive_gap_and_falls_back_only_when_all_fail():
    lengths = np.array([1., 1.3, 1.3, 1.6])
    assert analysis.winners(np.array([0., .01, .03, .07]), lengths) == (3, 1, 1)
    assert analysis.winners(np.array([-.03, -.02, -.01, 0.]), lengths) == (3, 0, 3)
    assert analysis.winners(np.array([-.03, -.02, -.02, -.02 + 1e-12]), lengths) == (1, 0, 1)


def test_survey_retains_relative_aim_and_shifts_all_posts_not_the_target(monkeypatch):
    q = np.array([1., 2., .1, math.sqrt(.5), 0., 0., math.sqrt(.5)])
    prefix = (np.array([[0., 0., .6, 0.]]),)
    monkeypatch.setattr(rank_routes, "replay", lambda _: SimpleNamespace(axis=[.6 - math.pi / 2], distance=[1.]))
    posts = [(1.5, 2.35), (1.5, 1.6), (2., 3.), (2., 1.)]
    monkeypatch.setattr(analysis.trial, "draw", lambda *args: (None, posts))
    sites, _, reach = analysis.frame(("gate", "left-native", 0), prefix, q)
    np.testing.assert_allclose(sites, [[.5, .35], [.5, -.4], [1., 1.], [1., -1.]])
    gaps, _ = analysis.clearance(sites, reach)
    for cm, row in zip(analysis.SHIFTS, gaps, strict=True):
        assert row[0] == pytest.approx(min(.35 + cm / 100, .4 - cm / 100) - .305)


def test_never_departed_has_no_survey_and_cannot_be_substituted_by_another_motion():
    ref = dict(room="centre", layout="left-block", seed="1", digest="walk", schedule="turn",
               departure="", inputs="", stop="timeout")
    row = dict(ref, policy="retry", path="", **dict.fromkeys(analysis.survey.POSE, ""))
    assert analysis.match(row, ref, None) is None
    with pytest.raises(ValueError, match="unexpected departure"):
        analysis.match(dict(row, x="0"), ref, None)
    with pytest.raises(ValueError, match="changed Retry"):
        analysis.match(dict(row, digest="other"), ref, None)
