import numpy as np
import pytest

from robot import alarm_scores, default_alarm


def test_contact_at_departure_is_still_a_future_event_not_an_earlier_strike():
    first = dict(first_s="8", touch="1")
    assert default_alarm.lead_time(first, 9) == -1
    assert default_alarm.lead_time(first, 8) == 0
    assert default_alarm.lead_time(first, 7) == 1
    assert default_alarm.lead_time(dict(first_s="", touch="0"), 7) == np.inf
    with pytest.raises(ValueError, match="first contact"):
        default_alarm.lead_time(dict(first_s="", touch="1"), 7)


def test_higher_cut_excludes_earlier_strikes_and_is_strict_even_when_scores_tie(monkeypatch):
    def fit(x, y, seed, point):
        assert point and len(x) == 2
        np.testing.assert_array_equal(y[:, 0], [0, 1])
        return [None] * 6

    monkeypatch.setattr(default_alarm.rank_fit, "fit", fit)
    monkeypatch.setattr(default_alarm, "predict", lambda data, x: x[:3])
    x = np.repeat(np.array([0., 1., .99, .98, .97, .1, .2, .3, .4, .5, .6, .7])[:, None], 10, axis=1)
    lead = np.array([np.inf, 0., -1., -2., 5., *([np.inf] * 7)])
    model = default_alarm.train(dict(inputs=x, lead=lead, reserved=np.arange(len(x)) >= 3))
    np.testing.assert_array_equal(model["mean"], .5)
    np.testing.assert_array_equal(model["cuts"], .6)
    result = default_alarm.decide([.6, .7, .2], model["cuts"], "spinhold", "wide+60")
    assert result["alarm"] == result["plain"] == result["clock"] == "spinhold"
    assert result["plan"] == result["offer"] == "wide+60"


def test_a_warning_does_not_create_a_detour_or_decide_which_one_to_offer():
    high, low = np.ones(3), np.zeros(3)
    a = default_alarm.decide(high, low, "spinhold", "spinhold")
    assert a["warn_alarm"] and a["alarm"] == a["plain"] == "spinhold"
    b = default_alarm.decide(high, low, "straight", "wide+60")
    assert b["alarm"] == b["offer"] == "straight" and b["plain"] == "wide+60"
    c = default_alarm.decide(low, high, "straight", "wide+60")
    assert c["offer"] == b["offer"] and c["alarm"] == "spinhold"
    with pytest.raises(ValueError, match="subset"):
        default_alarm.decide(low, high, "straight", "spinhold")


def test_matching_respects_steps_excludes_nonoffers_and_recounts_resampled_changes():
    weights = np.array([[1, 1, 1, 1, 1], [2, 1, 0, 0, 2], [0, 0, 2, 0, 3]])
    group = np.array([0, 0, 1, 1, 1])
    offered = np.array([1, 1, 1, 1, 0], bool)
    taken = np.array([1, 0, 1, 1, 0], bool)
    original = np.ones((5, 1))
    proposal = np.array([[3], [9], [11], [21], [1000]])
    totals = alarm_scores.matched(weights, group, offered, taken, original, proposal)
    np.testing.assert_allclose(totals[:, 0], [5 + (2 + 8) / 2 + 30, 5 + (4 + 8) * 2 / 3, 5 + 20])
    with pytest.raises(ValueError, match="without a proposal"):
        alarm_scores.matched(weights, group, offered, ~taken, original, proposal)


def test_warning_score_ignores_earlier_contacts_and_missing_choices_but_not_clear_misses():
    batch = []
    for t in (-2., 0., np.inf, None):
        row = dict(lead_s=t, departure=t is not None)
        for name in default_alarm.WARNINGS:
            row.update({f"risk_{name}": .75 if t is not None else None, f"warn_{name}": int(t is not None)})
        batch.append(row)
    alarm = next(alarm_scores.warnings({}, batch, np.ones((2, 4)), .25))
    assert (alarm["earlier"], alarm["at_risk"], alarm["strikes"]) == (1, 2, 1)
    assert alarm["brier"] == (.25**2 + .75**2) / 2
    assert alarm["true_alarm"] == alarm["false_alarm"] == alarm["below_one_s"] == 1


def test_freeing_alarm_and_freeing_replacement_are_different_bounds():
    batch = [dict(departure=1, offer=1, warn_alarm=0, touch=1, clean=2),
             dict(departure=1, offer=0, warn_alarm=1, touch=1, clean=4),
             dict(departure=0, offer=0, warn_alarm=None, touch=1, clean=0)]
    limits = alarm_scores.bounds(batch)
    assert limits["free_switch_min_touch"] == limits["free_route_min_touch"] == 2
    assert limits["any_route_min_touch"] == limits["no_departure_touch"] == 1
    assert limits["any_route_max_clean"] == 2
    assert limits["free_switch_max_clean"] == limits["free_route_max_clean"] == 1
