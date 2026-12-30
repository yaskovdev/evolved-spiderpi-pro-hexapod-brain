import numpy as np
import pytest

from robot import early_rest_report as report, early_rest_trial as trial


def ending(tick, hit, touch=0):
    return dict(tick=tick, stop="rest", touch=touch, hit=hit, clean=int(hit and not touch))


def test_first_chance_is_not_the_best_chance_in_hindsight():
    predictions = [dict(tick=t, now=p, after=.8, choice=int(t == 100))
                   for t, p in [(25, .25), (50, .5), (75, .6), (100, .75)]]
    endings = dict(choice=ending(100, 0, 1), at25=ending(25, 0), at50=ending(50, 1, 1), at75=ending(75, 1))
    choices = report.select(predictions, endings)
    assert choices == dict(first="at50", quarter="at25")
    outcome = report.opportunity(endings, choices)
    assert outcome["gain"] == outcome["avoided"] == 1
    assert outcome["first_gain"] == outcome["quarter_gain"] == 0
    del endings["at75"]
    with pytest.raises(ValueError, match="missing"):
        report.select(predictions, endings)


def test_one_shared_early_stop_cannot_cancel_a_previous_request():
    base = trial.Rest()
    for tick, now, after, choice in [(25, .2, .6, 0), (50, .55, .7, 0), (75, .55, .56, 1)]:
        assert not base(tick, dict(now=[now], gap=[.2], next_step=[after], choice=[choice]))
    (tick, rule), = trial.branches(base.estimates)
    assert tick == 50
    assert rule(50, dict(now=[.55], gap=[.2], next_step=[.7], choice=[0]))
    endings = dict(choice=ending(75, 1), at50=ending(50, 0))
    choices = report.select(base.estimates, endings)
    assert choices == dict(first="at50", quarter="at50")
    assert report.opportunity(endings, choices)["first_loss"] == 1
    assert report.select(base.estimates[2:], dict(choice=ending(75, 1))) == dict(first="choice", quarter="choice")


def test_lowering_can_change_contacts_only_after_the_same_input_prefix():
    ref = dict(action=np.zeros((50, 4)), q=np.zeros((51, 27)), signal=np.zeros((11, 6)), initial=np.ones(2),
               decision=np.zeros((2, 18)), touch=np.zeros(1000), belly=np.zeros(1000))
    ref["decision"][:, 0] = 25, 50
    alt = {k: v.copy() for k, v in ref.items()}
    alt.update(action=alt["action"][:25], decision=alt["decision"][:1], signal=alt["signal"][:6])
    alt["decision"][0, -1] = 1
    alt["touch"][500] = 1
    trial.prefix(ref, alt, 25)
    alt["touch"][499] = 1
    with pytest.raises(AssertionError):
        trial.prefix(ref, alt, 25)
    alt["touch"][499] = 0
    alt["signal"] = alt["signal"][:-1]
    with pytest.raises(AssertionError):
        trial.prefix(ref, alt, 25)


def test_contact_on_the_first_tick_of_lowering_is_not_too_late_to_avoid():
    old = dict(ending(50, 0, 1), seconds=2., first_s=1.)
    early = dict(ending(25, 1), seconds=1.)
    assert report.timing(dict(choice=old))["phase"] == "no_call"
    result = report.timing(dict(choice=old, at25=early))
    assert result["phase"] == "in_time" and result["preventable"]
    old["first_s"] = .998
    result = report.timing(dict(choice=old, at25=dict(early, touch=1, clean=0)))
    assert result["phase"] == "too_late" and not result["preventable"]
