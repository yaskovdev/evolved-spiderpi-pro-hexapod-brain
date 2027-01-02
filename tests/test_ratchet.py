import numpy as np
import pytest

from spider import ratchet


def rows(cells, n, score=0.0, blows=0, end=0, lived=7200.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for flat, world in cells:
        for k in range(n):
            out.append(dict(seed=str(k), flat=flat, world=world, seconds="7200", lived=str(lived), end=str(end),
                            blows=str(blows(k) if callable(blows) else blows),
                            score=str((score(flat, k) if callable(score) else score) + rng.normal(0, 0.5))))
    return out


CELLS = [("home", "nominal"), ("home", "robust")]


def test_tango_does_not_collapse_at_zero_discordant_pairs():
    estimate, lower, upper = ratchet.tango(0, 0, 100)
    assert estimate == 0 and upper == pytest.approx(ratchet.Z ** 2 / (100 + ratchet.Z ** 2), rel=1e-3)
    assert lower == pytest.approx(-upper, rel=1e-3)


def test_a_clear_gain_is_accepted_and_a_cell_significantly_lower_vetoes_it():
    best = rows(CELLS, 150, seed=1)
    gain = rows(CELLS, 150, score=1.0, seed=1)
    decision, found = ratchet.judge(best, gain, "measure", resamples=200)
    assert decision == "accepted" and found["measure"][1] > 0
    # A big gain in one cell, a significant loss in the other: the mean grows, the veto rejects it.
    mixed = rows(CELLS, 150, score=lambda flat, k: 0.0, seed=1)
    for r in mixed:
        r["score"] = str(float(r["score"]) + (3.0 if r["world"] == "nominal" else -0.5))
    decision, found = ratchet.judge(best, mixed, "measure", resamples=200)
    assert found["measure"][1] > 0 and found["lower"] == [("home", "robust")] and decision == "rejected"


def test_fewer_blows_by_the_permutation_test_within_pairs():
    best = rows(CELLS, 150, blows=1, seed=2)
    change = rows(CELLS, 150, blows=0, seed=2)
    decision, found = ratchet.judge(best, change, "blows", resamples=2000)
    observed, low, high, fewer, more = found["blows"]
    assert observed == pytest.approx(-12.0) and high < 0 and fewer < 0.001 and decision == "accepted"
    # A pair apart in each cell: the permutation test sees both coins falling the same way (a quarter), not a gain.
    one = rows(CELLS, 150, blows=lambda k: 0, seed=2)
    few = rows(CELLS, 150, blows=lambda k: int(k == 0), seed=2)
    decision, found = ratchet.judge(few, one, "blows", resamples=4000)
    assert found["blows"][3] == pytest.approx(0.25, abs=0.03) and decision == "rejected"


def test_an_earlier_death_leaves_a_measure_gain_undetermined():
    best = rows(CELLS, 150, seed=3)
    change = rows(CELLS, 150, score=1.0, seed=3)
    change[0].update(end="1", lived="3600")
    decision, found = ratchet.judge(best, change, "measure", resamples=200)
    assert found["earlier"] == 1 and decision == "undetermined"


def test_an_earlier_death_is_judged_against_the_best_system_cut_at_it(tmp_path):
    from spider import forage2d
    best = rows(CELLS, 600, seed=3)
    change = rows(CELLS, 600, score=1.0, seed=3)
    change[0].update(end="1", lived="3600")
    decisions = []
    for then in (float(best[0]["score"]) - 1.0, 2000.0):
        path = tmp_path / f"{then}.tsv.gz"
        forage2d.write_journal([(0, 3590.0, "tick", then - 5.0, 0.5, 0.0, 0.0, 0.0, 0.0, False, True),
                                (0, 3600.0, "tick", then, 0.5, 0.0, 0.0, 0.0, 0.0, False, True),
                                (0, 3610.0, "tick", then + 5.0, 0.5, 0.0, 0.0, 0.0, 0.0, False, True)], path)
        best[0]["journal"] = str(path)
        decision, found = ratchet.judge(best, change, "measure", resamples=200)
        assert found["earlier"] == 1
        decisions.append(decision)
    # Cut where it had less than the change: the gain holds; where it had far more: the early death paid.
    assert decisions == ["accepted", "rejected"]


def test_only_the_ratchets_seeds_in_one_world_are_compared():
    best = [dict(r, seed=str(2_000_000 + int(r["seed"])), config="SPIDER_A=1 --teach x", commit="a1")
            for r in rows(CELLS, 3)]
    change = [dict(r, config="SPIDER_A=1 --teach y", commit="b2") for r in best]
    assert ratchet.provenance(best, change) == []
    assert any("outside the ratchet's" in p for p in ratchet.provenance(rows(CELLS, 3), rows(CELLS, 3)))
    assert "the two ran different arenas" in ratchet.provenance(best, change[1:])
    other = [dict(r, config="SPIDER_A=2 --teach y") for r in change]
    assert "the two ran in different worlds or lengths of life" in ratchet.provenance(best, other)
    assert "change: more than one configuration or commit" in ratchet.provenance(best, change[:-1] + [other[-1]])
