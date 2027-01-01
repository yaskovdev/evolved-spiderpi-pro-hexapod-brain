import numpy as np
import pytest

from robot import paired_question as policy, paired_question_fit, route_forest as forest


def menus(n):
    x = np.zeros((n, 2, len(policy.QUESTIONS)))
    y = np.zeros((n, 2, len(policy.ROUTES), 3), dtype=np.int64)
    return paired_question_fit.Menus(np.arange(n), x, y)


def test_a_missing_partner_costs_the_pair_but_does_not_erase_the_other_departure():
    m = menus(2)
    m.observed[0, 0] = np.nan
    m.outcomes[0, 1, 3] = [1, 0, 0]
    m.outcomes[1, :, 3] = [1, 0, 0]
    ids, _, scores = forest.examples(m)
    assert ids.tolist() == [0, 1, 1]
    assert scores[:, 3, 0].tolist() == [0, 1, 1]
    assert scores[:, 3, 2].tolist() == [1, 1, 1]
    m.outcomes[0, 0, 3, 0] = 1
    with pytest.raises(ValueError, match="without a departure"):
        forest.examples(m)


def test_the_route_winning_no_leaf_can_beat_every_winner_with_equal_tree_weight():
    counts = np.array([[10], [10], [100]])
    totals = np.zeros((3, 1, len(policy.ROUTES), 4), dtype=np.int64)
    for i, n in enumerate(counts[:, 0]):
        totals[i, 0, i, [0, 2]] = n
        totals[i, 0, 3, [0, 2]] = n // 2
        totals[i, 0, 4, 2] = n
    f = forest.Forest(np.full(counts.shape, -1), np.zeros(counts.shape), counts, totals)
    pooled, vote, solo, votes = f.decisions(np.zeros(len(policy.QUESTIONS)))
    assert (pooled, vote, solo, votes[pooled]) == (3, 0, 4, 0)


def test_neither_repeated_rows_nor_estimation_outcomes_can_grow_a_split(monkeypatch):
    monkeypatch.setattr(forest, "TREES", 1)
    m = menus(64)
    grow, estimate = next(forest.partitions(m.draws))
    m.observed[::2, :, forest.PLAN] = 1.
    m.outcomes[::2, :, 0, 0] = 1
    m.outcomes[1::2, :, 1, 0] = 1
    before = forest.fit(m, len(policy.QUESTIONS))
    assert before.feature[0, 0] == forest.PLAN
    assert forest.fit(m, forest.PLAN).feature[0, 0] == -1
    m.outcomes[estimate] = 0
    m.outcomes[estimate, :, 2, 0] = 1
    after = forest.fit(m, len(policy.QUESTIONS))
    np.testing.assert_array_equal(before.feature, after.feature)
    assert after.decisions(m.observed[0, 0])[0] == 2
    assert before.decisions(m.observed[0, 0])[0] == 0
    m.observed[grow, :, forest.PLAN] = 0.
    m.observed[grow[:7], :, forest.PLAN] = 1.
    assert forest.fit(m, len(policy.QUESTIONS)).feature[0, 0] == -1


def test_locked_scores_can_be_recovered_from_held_out_walks_and_detect_a_changed_contact(tmp_path, monkeypatch):
    from robot import route_forest_lock as lock

    monkeypatch.setattr(forest, "TREES", 3)
    m = menus(64)
    m.outcomes[:, :, 8, 0] = 1
    m.outcomes[:, :, 7, 1:] = [1, 18]
    model = forest.fit(m, forest.PLAN)
    rules = "policy\tsearch\tquestion\tcut\tyes\tno\n" + "".join(
        f"{name}\tretry\t\t\tspinhold\t\n" for name in policy.POLICIES)
    path = tmp_path / "frozen.zip"
    path.write_bytes(lock.pack(rules.encode(), dict(forest=model, plan=model)))
    policies = lock.policies(path)
    assert policies["forest"].decide(m.observed[0, 0]) == (None, policy.ROUTES[8])
    assert policies["flat"].decide(m.observed[0, 0]) == (None, "spinhold")
    lock.audit(m, policies["forest"].forest, forest.PLAN)
    m.outcomes[:, :, 7, 2] = 20
    with pytest.raises(ValueError, match="held-out"):
        lock.audit(m, policies["forest"].forest, forest.PLAN)


def test_audit_rejects_a_vote_invented_for_the_chosen_route_and_a_spurious_step(monkeypatch):
    from robot import rank_routes, route_forest_report as report, route_forest_trial as trial

    monkeypatch.setattr(forest, "TREES", 3)
    m = menus(64)
    m.outcomes[:, :, 5, 0] = 1
    rule = forest.Rule("forest", forest.fit(m, forest.PLAN))
    scan = policy.Scan(None, rule, None)
    scan.inputs = np.zeros((len(rank_routes.MENU), rank_routes.PLAN + 38))
    scan.inputs[0, 2] = np.nextafter(.6, 1.)
    route = scan.select(None)
    row = dict(schedule="turn", side="", tick="", override="0", inputs="history", leave="500", answer="",
               bend=".1", request=route, path=route, **trial.record(scan, []))
    row["votes"] = str(row["votes"])
    assert float.fromhex(row["features"].split(",")[policy.QUESTIONS.index("bearing")]) == scan.inputs[0, 2]
    report.check(row, rule, [], {})
    with pytest.raises(ValueError, match="vote count"):
        report.check(dict(row, votes="1"), rule, [], {})
    with pytest.raises(ValueError, match="features"):
        report.check(dict(row, features=""), rule, [], {})
    scan.side = 1
    with pytest.raises(ValueError, match="features"):
        report.check(dict(row, **trial.record(scan, [])), rule, [], {})
