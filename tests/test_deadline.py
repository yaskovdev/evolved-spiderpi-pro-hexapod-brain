import numpy as np
import pytest

from robot import deadline_report, deadline_trial


def test_new_choice_after_timeout_must_match_spinhold_until_lowering_would_start():
    old = dict(spinhold_action=np.zeros((2, 4)), spinhold_q=np.zeros((4, 3)), spinhold_belly=np.zeros(60))
    new = {k.replace("spinhold", "wide+84"): v.copy() for k, v in old.items()}
    previous = dict(arm="spinhold", bend="", stop="timeout", seconds="64")
    current = dict(stop="rest", seconds="70")
    new["wide+84_q"][3] = 2.
    new["wide+84_belly"][40] = 1.
    deadline_trial.prefix(old, new, "wide+84", previous, current)
    new["wide+84_belly"][39] = 1.
    with pytest.raises(AssertionError, match="belly"):
        deadline_trial.prefix(old, new, "wide+84", previous, current)
    with pytest.raises(ValueError, match="missing previous route"):
        deadline_trial.prefix(old, new, "wide+84", dict(previous, bend="0.0"), current)


def test_early_rest_must_reproduce_the_final_descent_as_well_as_the_walk():
    row = dict(arm="spinhold", stop="rest", seconds="22")
    data = dict(spinhold_action=np.zeros((2, 4)), spinhold_touch=np.zeros(60))
    with pytest.raises(AssertionError, match="touch"):
        deadline_trial.prefix(data, dict(data, spinhold_touch=np.r_[np.zeros(59), 1]), "spinhold", row, row)


def test_a_late_departure_is_not_a_recovery_of_a_landing_lost_by_going_wide():
    key = ("view-mid-silent", "left-twin", 3740001)
    wait = dict(stop="timeout", seconds="64", touch="0", hit="0", clean="0", any_load=0, loaded="0", bend="")
    previous = {a: dict(wait, arm=a) for a in deadline_trial.decoy_trial.CONTROLS}
    current = {a: dict(r, seconds="96") for a, r in previous.items()}
    current["spinhold"]["bend"] = "0.0"
    current["wide+84"] = dict(wait, arm="wide+84", bend="0.84", stop="rest", seconds="92",
                              hit="1", clean="1", loaded="1", any_load=1)
    current["wide-84"] = dict(wait, arm="wide-84", bend="-0.84", seconds="96", touch="1")
    _, rows = deadline_report.batches({key: previous}, {key: current})
    good, bad = rows[-2:]
    assert good["old_arm"] == "spinhold" and good["late_choice"] and good["late_clean"]
    assert not good["lost_to_timeout"] and not good["recovered"]
    assert bad["late_contact"] and not bad["late_clean"]
