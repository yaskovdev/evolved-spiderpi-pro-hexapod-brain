from robot import search_menu_fixed as fixed, search_menu_pairs as pairs


def case(**actions):
    return dict(motions={name: dict(clean=int(result == "clean"), touch=int(isinstance(result, int)),
                                    contact_s=result / 1000 if isinstance(result, int) else 0.)
                         for name, result in actions.items()})


def test_fixed_prefers_both_clean_to_more_individual_hits_and_never_reads_a_held_draw():
    shared = case(turn="miss", left0="clean", right0="clean")
    other = case(turn="miss", left0="clean", right0=2)
    one = case(turn="miss", left0="miss", right0="clean")
    neither = case(turn="miss")
    draws = {5: [(shared, other), (one, neither), (one, neither)], 7: None}
    assert fixed.fit(draws, [5], ("turn", "left0", "right0")) == "left0"
    assert fixed.execute(neither, "right0") is neither["motions"]["turn"]


def test_fixed_breaks_pair_ties_by_contacts_clean_hits_time_then_list_order():
    both = case(turn=2, left0="clean", right0="clean")
    choices = ("turn", "left0", "right0")
    for other, expected in ((case(turn="miss", left0=6, right0="miss"), "right0"),
                            (case(turn="miss", left0=6, right0=8), "left0"),
                            (case(turn="miss", left0=6, right0=4), "right0"),
                            (case(turn="miss", left0=6, right0=6), "left0")):
        assert fixed.fit({1: [(both, other)]}, [1], choices) == expected
    assert fixed.fit({1: [(case(turn="clean"), case(turn="miss"))]}, [1], choices) == "turn"


def test_pause_control_changes_only_a_late_release_not_an_allowed_original_step():
    veto = dict(delay=0, reveal=None)
    late = dict(delay=1, reveal=-1)
    assert fixed.controls([veto, late]) == dict(turn="turn", reveal="turn", hold="pause1", retry="right1")
    assert fixed.controls([dict(delay=0, reveal=1), late]) == dict(
        turn="turn", reveal="left0", hold="left0", retry="left0")
    assert set(fixed.controls([veto]).values()) == {"turn"}


def flank(retry, **actions):
    g = case(**actions)
    g.update(dict.fromkeys(pairs.POLICIES, g["motions"]["turn"]))
    g.update(history=None, search=dict(retry=retry))
    g["retry-gain"] = g["motions"][retry]
    return g


def test_an_individual_success_and_a_veto_fallback_are_not_a_common_step():
    a = flank("left0", turn="miss", left0="clean", pause0="clean")
    b = flank("right0", turn="clean", right0="clean", pause0="clean")
    a["fixed"], b["fixed"] = (fixed.execute(g, "left0") for g in (a, b))
    d = pairs.compare((a, b))
    assert d["fixed"] == d["retry-gain"] == d["wait"] == 1
    assert not d["full"] and d["full_conflict"] and d["first_conflict"]
    assert not d["full_one_missing"] and not d["full_both_missing"]


def test_later_rescue_must_be_after_both_first_openings_and_not_merely_a_pause():
    a = flank("left0", turn=10, left0=10, left1="clean", pause1="clean")
    b = flank("left1", turn="miss", left1="clean", pause1="clean")
    d = pairs.compare((a, b))
    assert d["full"] and d["wait"] and not d["first"] and not d["later_rescue"]
    for g in (a, b):
        g["motions"]["right2"] = g["motions"]["left1"]
    d = pairs.compare((a, b))
    assert d["later"] == "right2" and d["later_rescue"] and d["gain_after_step"]
    del b["motions"]["right2"]
    del b["motions"]["left1"]
    d = pairs.compare((a, b))
    assert not d["full"] and d["full_one_missing"] and not d["full_conflict"]
