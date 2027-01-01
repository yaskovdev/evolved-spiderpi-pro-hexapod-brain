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


def test_intermediate_positions_preserve_the_start_other_posts_and_sensor_errors():
    from robot import route_fallback_trial as trial

    for layout in ("left-native", "right-block"):
        seed = trial.PILOT[0]
        start, posts, mask, ghost = trial.draw("gate", seed, layout)
        for name, fraction in (("quarter", .75), ("threequarters", .25), ("centre", 0)):
            body, moved, hidden, error = trial.draw(name, seed, layout)
            assert body == start and error == ghost
            assert moved[0] == (posts[0][0], fraction * posts[0][1])
            assert moved[1:] == posts[1:]
            np.testing.assert_array_equal(hidden, mask)
    with pytest.raises(ValueError, match="mixed"):
        trial.loader([trial.PILOT[0], trial.SEEDS[0]])


def test_assignment_uses_only_the_shared_prefix_and_must_match_the_online_motion():
    from robot import route_fallback_report as report

    test = fallback.Test("seconds", 10., False)
    expert = paired_question.Rule("retry", "", None, "straight", "")
    rule = fallback.Rule(fallback.Condition("solo", (test,)), expert)
    rules = dict.fromkeys(fallback.METHODS, rule)
    x = np.zeros(len(paired_question.QUESTIONS))
    x[2] = 10.
    retry = dict(schedule="turn", tick="", leave="100", features=",".join(map(float.hex, x)),
                 inputs="prefix", request="gain", path="hold-24", digest="old", answer="", clean="1")
    solo = dict(retry, request="straight", path="straight", digest="new", clean="0")
    group = dict(retry=retry, solo=solo, floor=dict(solo, answer="1"))
    report.assign(group, rules)
    assert group["floor"]["digest"] == "new" and group["floor"]["clean"] == "0"
    with pytest.raises(ValueError, match="online"):
        report.assign(dict(retry=retry, solo=solo, floor=dict(solo, answer="1", digest="wrong")), rules)
    with pytest.raises(ValueError, match="different search"):
        report.assign(dict(retry=retry, solo=dict(solo, inputs="elsewhere")), rules)
    stopped = dict(retry, inputs="", features="", leave="", path="", request="")
    group = dict(retry=stopped, solo=stopped)
    report.assign(group, rules)
    assert group["floor"]["source"] == "retry" and not group["floor"]["answer"]


def test_random_handover_matches_step_groups_and_ignores_refusals():
    from robot import route_fallback_report as report, route_fallback_trial as trial

    rule = fallback.Rule(fallback.Condition("solo"), None)
    rules = dict.fromkeys(fallback.METHODS, rule)
    ref = dict(touch=0, hit=0, clean=0)
    cases = {}
    for room, (_, layout, seed) in trial.view_route_trial.starts(trial.PILOT, rooms=trial.ROOMS):
        step, left = seed == trial.PILOT[0], layout.startswith("left")
        retry = dict(ref, leave="99" if step or left else "", tick="50" if step else "")
        solo = dict(ref, hit=int(step and left), clean=int(step and left))
        picked = dict(solo if step and left else retry, answer=str(int(step and left)))
        cases[room, layout, seed] = dict(retry=retry, solo=solo, **dict.fromkeys(fallback.METHODS, picked))
    rows = list(report.comparisons(cases, rules, trial.PILOT, pilot=True))
    assert [r["estimate"] for r in rows if r["metric"] == "clean_vs_random"] == [2, 2]
