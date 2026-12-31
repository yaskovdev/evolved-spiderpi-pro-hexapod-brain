from robot import shared_report as report

PATHS = ("wide+84", "wide-84", "straight")


def result(*clean, departed=True):
    g = {a: {"clean": str(int(a in clean))} for a in ("spinhold", *PATHS, "rank")}
    g["spinhold"]["bend"] = "0.0" if departed else ""
    return g


def test_only_a_route_clean_on_every_side_can_resolve_a_conflict():
    left, right = result("wide-84", "straight"), result("wide+84", "straight")
    pair = report.compare([left, right], PATHS)
    assert pair["old_conflict"] and pair["resolved"] and pair["fixed_labels"] == "straight"
    four = report.compare([left, right, result("wide-84"), result("wide-84")], PATHS)
    assert four["conflict"] and not four["missing"] and not four["resolved"]
    missing = report.compare([left, result(departed=False)], PATHS)
    assert missing["missing"] == missing["departures"] == 1 and not missing["conflict"]


def test_a_shared_rule_is_not_necessarily_a_shared_fixed_bend():
    pair = report.compare([result("spinhold", "wide-84"), result("spinhold", "wide+84")], PATHS)
    assert pair["common"] and pair["fixed_conflict"] and not pair["fixed_common"]


def test_different_paths_for_different_draws_do_not_count_as_one_global_choice():
    rows = [dict(condition="both", seed=i, **report.compare([result(p)] * 4, PATHS)) for i, p in enumerate(PATHS)]
    scores = {r["metric"]: r for r in report.intervals(rows, PATHS, range(3))}
    assert scores["fixed_common"]["count"] == 3 and scores["best_fixed"]["count"] == 1
    assert scores["over_best_fixed"]["count"] == 2 and scores["over_best_fixed"]["low"] == 0
