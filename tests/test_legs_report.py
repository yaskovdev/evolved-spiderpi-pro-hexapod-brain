import pytest

from spider import legs_report, seeds


def whole(use="validation", n=2, seconds=7200.0, **over):
    """A whole set's rows: every training flat in both worlds, n arenas each from k 0."""
    rows = []
    for flat in legs_report.TRAINING_FLATS:
        path = "worlds/flat.json" if flat == "home" else f"worlds/train/{flat}.json"
        for world in seeds.WORLDS:
            for k in range(n):
                rows.append(dict(seed=str(seeds.cell_seed(use, flat, world, k)), flat=path, world=world,
                                 brain="teacher", config="SPIDER_X=1 --seconds 7200", commit="abc1234",
                                 score="0.5", lived=str(seconds), died="0", fell="0", blows="0", paid="0",
                                 touching="0", touching_awake="0", seconds=str(seconds), touch_price="0.001",
                                 blow_price="1", **over))
    return rows


def test_a_whole_set_is_judged_and_a_broken_one_is_not():
    rows = whole()
    assert legs_report.problems(rows) == []
    assert any("no arenas in 19 robust" in p for p in legs_report.problems(rows[:-2]))
    assert any("twice" in p for p in legs_report.problems(rows + rows[-1:]))
    mixed = rows[:-1] + [dict(rows[-1], config="SPIDER_X=2 --seconds 7200")]
    assert any("mixed" in p for p in legs_report.problems(mixed))
    assert any("different arenas" in p for p in legs_report.problems(rows[:-1]))
    trained = [dict(r, seed=str(int(r["seed"]) - 1_000_000)) if i == 0 else r for i, r in enumerate(whole("ratchet"))]
    assert any("training seed" in p for p in legs_report.problems(trained))


def test_the_weeks_bound_catches_blows_in_runs_that_poissons_misses():
    # 16 weeks, all 3 blows in one: Poisson's bound over all the lives (about 0.069 a day) takes them as independent,
    # the bootstrap over weeks sees the resamples that draw that week twice or more.
    week = str(legs_report.WEEK)
    rows = [dict(blows="0", lived=week)] * 15 + [dict(blows="3", lived=week)]
    rate, _, poisson = legs_report.blows_a_day(rows)
    assert poisson == pytest.approx(0.069, abs=0.002)
    assert legs_report.week_upper(rows) > poisson
    none = [dict(blows="0", lived=week)] * 16
    assert legs_report.blows_a_day(none)[2] == pytest.approx(0.027, abs=0.001)


def test_the_screening_needs_every_cell_above_0_without_death_and_the_blows_pooled():
    rows = whole(n=3)
    rows[0] = dict(rows[0], died="1")
    by_flat, by_all = {}, {}
    for r in rows:
        by_flat.setdefault(("validation", r["world"], legs_report.flat_name(r)), []).append(r)
        by_all.setdefault(("validation", "all", "all"), []).append(r)
    for r in rows:
        r["score"] = str(0.5 + 0.01 * (int(r["seed"]) % 3))
    said = legs_report.screening(legs_report.judged(by_flat), legs_report.judged(by_all), [7200.0])
    assert said.startswith("screening failed") and "nominal home" in said
    rows[0]["died"] = "0"
    said = legs_report.screening(legs_report.judged(by_flat), legs_report.judged(by_all), [7200.0])
    assert said.startswith("screening passed")
    for r in rows:
        r["blows"] = "0.2"  # 0.2 blows in 2 h: 2.4 a day pooled
    said = legs_report.screening(legs_report.judged(by_flat), legs_report.judged(by_all), [7200.0])
    assert said.startswith("screening failed") and "2.40 blows a day" in said
