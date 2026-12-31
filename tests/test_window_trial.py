import numpy as np
import pytest

from robot import watch_audit, watch_clock, window_trial


def test_latched_watch_survives_reentry_but_never_delays_the_survey_exit():
    patch = np.array([[-1., -1.], [1., 1.]])
    for last in (.1, 1.):
        watch = window_trial.Watch(patch, lambda p: p[1] >= .2, 2)
        assert not watch(np.array([0., 0.]))
        assert not watch(np.array([0., .25]))
        assert watch(np.array([0., last])) == (last == 1.)
        if last != 1.:
            assert watch(np.array([0., last]))


def test_crossing_reconstructed_from_the_first_tick_not_the_final_position():
    disc = np.array([.8, -1.4])
    q = np.array([[0., 0.], [0., .25], [0., .1], [0., 0.]])
    args = disc, .002, np.zeros(2), "pilot"
    assert watch_audit.boundary(q, "edge", *args, 2) == (1, np.inf)
    watch_audit.boundary(q[:-1], "rest", *args, 2)
    with pytest.raises(ValueError, match="wrong boundary"):
        watch_audit.boundary(q, "rest", *args, 2)
    with pytest.raises(ValueError, match="wrong boundary"):
        watch_audit.boundary(q, "edge", *args, 1)
    q[2, 0] = 1.4
    assert watch_audit.boundary(q[:-1], "edge", *args, 2) == (1, 2)


def test_watch_keeps_fallback_fixes_and_signed_time_to_the_last_gait_tick():
    events = [(1., [200, 630, 5]), (1.1, None), (1.2, [210, 580, None])]
    rows = list(watch_clock.previews(events, 1.19))
    record = watch_clock.check(rows, "edge", "edge 210.0,580.0")
    assert record["last_fix"] == "outline" and record["outlines"] == record["tags"] == 1
    assert record["last_inside_s"] == pytest.approx(.19)
    assert record["last_preview_s"] == pytest.approx(-.01)
    with pytest.raises(ValueError, match="unmatched boundary"):
        watch_clock.check(rows, "lost", "lost tag")
    with pytest.raises(ValueError, match="different edge"):
        watch_clock.check(rows, "edge", "edge 210.0,580.1")
