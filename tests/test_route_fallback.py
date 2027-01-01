import numpy as np
import pytest

from robot import paired_question, route_fallback as fallback


def sample(n):
    x = np.zeros((n, 4, 2, len(paired_question.QUESTIONS)))
    changes = np.zeros((n, 4, 2, 3, 4), dtype=np.int64)
    return x, changes


def test_pool_gives_away_the_fourth_group_and_floor_does_not():
    x, changes = sample(32)
    changes[:, :3, :, 0, :3] = 1
    changes[:, 3, :, 0, :3] = -1
    changes[:8, :, :, 1, :3] = 1
    best = fallback.fit(x, changes)
    assert best["pool"][1] == fallback.Condition("flat")
    assert best["floor"][1] == fallback.Condition("forest")
    assert best["floor"][0][:4] == (16, 64, 64, 64)
    assert best["shuffle"][1] == fallback.Condition("flat")


def test_two_sensor_tests_may_be_needed_but_neither_is_available_to_short():
    x, changes = sample(64)
    x[32:, :, :, 10] = 1.
    x[16:48, :, :, 15] = 1.
    changes[..., 2, :3] = -1
    changes[32:48, :, :, 2, :3] = 1
    best = fallback.fit(x, changes)
    c = best["floor"][1]
    assert c.delegate == "solo"
    assert len(c.tests) == 2
    assert [i for i, row in enumerate(x) if c.accepts(row[0, 0])] == list(range(32, 48))
    assert best["short"][1] == fallback.Condition("retry")
    rule = fallback.Rule(c, paired_question.Rule("retry", "", None, "straight", ""))
    assert rule.decide(x[32, 0, 0]) == (True, "straight")
    assert rule.decide(x[16, 0, 0]) == (False, "gain")


def test_support_counts_departing_draws_not_flanks_or_non_departures():
    x, changes = sample(64)
    x[:15, :, :, 0] = 1.
    changes[..., 1, :3] = -1
    changes[:15, :, :, 1, :3] = 1
    x[15] = np.nan
    with pytest.raises(ValueError, match="without a departure"):
        fallback.fit(x, changes)
    changes[15] = 0
    assert fallback.fit(x, changes)["floor"][1] == fallback.Condition("retry")
    x[15] = x[14]
    changes[15] = changes[14]
    assert fallback.fit(x, changes)["floor"][1].delegate == "forest"
