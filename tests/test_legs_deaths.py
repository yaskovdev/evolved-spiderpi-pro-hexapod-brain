"""exp465's breakdown (spider/legs_deaths.py)."""
import numpy as np
import pytest

from spider import forage2d


def test_posts_are_told_apart_as_walls_furniture_and_chairs(monkeypatch):
    from spider import flat, legs_deaths
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setenv("SPIDER_CHAIRS", "3")
    (_, centres, radii), _, _, _ = flat.arena(flat.load("worlds/flat.json"), 2000000, 4)
    kind = legs_deaths.kinds(centres, radii, "worlds/flat.json")
    assert (kind == "chairs").sum() == 12 and (kind[-12:] == "chairs").all()
    assert (kind == "furniture").sum() > 0 and (kind == "walls").sum() > 0
    assert not (kind == "other").any()


@pytest.fixture(autouse=True)
def test_uses_apart(tmp_path, monkeypatch):
    from spider import legs_report
    monkeypatch.setattr(legs_report, "TEST_USES", tmp_path / "test-uses.tsv")


def verdict(out):
    return [l for l in out.strip().splitlines() if not l.startswith("use ")][-1]


def judged_rows(path, seconds, score, blows, kind="test", lived=None, died=0, arenas=16):
    """A whole legs table (body3d teacher --each's columns): every flat of the kind in both worlds, the cell's seeds."""
    import csv
    from spider import legs_report, seeds
    columns = ("seed", "flat", "world", "fell", "score", "lived", "died", "dockings", "touching", "asleep", "blows",
               "touching_awake", "seconds", "blow_price", "touch_price")
    if kind == "test":
        flats = [(f"worlds/test/{f}.json", f"t{f}") for f in legs_report.test_flats()]
    else:
        flats = [("worlds/flat.json" if f == "home" else f"worlds/train/{f}.json", f) for f in legs_report.TRAINING_FLATS]
    use = "validation" if kind == "validation" else "ratchet"
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(list(columns) + [f"flat_{c}" for c in columns[4:]] + ["brain", "config", "commit"])
        for flat, name in flats:
            for world in seeds.WORLDS:
                for k in range(arenas):
                    b, t = blows(k) if callable(blows) else blows, seconds if lived is None else lived(k)
                    one = [score + 0.1 * (k % 4), t, int(k < died), 10, 5.0, 100.0, b, 5.0, seconds, 1.0, 0.006]
                    w.writerow([seeds.cell_seed(use, name, world, k), flat, world, 0] + one + one
                               + ["teacher", "--seconds", "abc1234"])


def test_legs_report_gives_no_verdict_on_2_hour_lives(tmp_path, capsys):
    from spider import legs_report
    judged_rows(tmp_path / "short.tsv", 7200.0, 3.0, 0)
    legs_report.main([str(tmp_path / "short.tsv")])
    out = capsys.readouterr().out
    assert "no verdict" in out and "solved" not in out


def test_legs_report_solves_only_a_weeks_lives_clear_of_0_and_of_a_blow_a_day(tmp_path, capsys):
    from spider import legs_report
    week = 604800.0
    for score, blows, kind, said in ((3.0, 0, "test", "solved"),
                                     (3.0, 14, "test", "not solved"),
                                     (-0.5, 0, "test", "not solved"),
                                     (3.0, 0, "training", "no verdict: no test arenas"),
                                     (3.0, 0, "validation", "no verdict: no test arenas")):
        judged_rows(tmp_path / "week.tsv", week, score, blows, kind)
        legs_report.main([str(tmp_path / "week.tsv")])
        assert verdict(capsys.readouterr().out).startswith(said)


def test_legs_report_pools_the_blows_over_all_the_lives(tmp_path, capsys):
    """8 blows in a life cut short at a day, none in 15 weeks' lives: 8 over 106 days pooled (0.08 a day), not the
    lives' mean of 0.5 a day."""
    from spider import legs_report
    week = 604800.0
    judged_rows(tmp_path / "week.tsv", week, 3.0, lambda k: 8 if k == 0 else 0,
                lived=lambda k: legs_report.DAY if k == 0 else week)
    legs_report.main([str(tmp_path / "week.tsv")])
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.startswith("test") and "nominal" in l and " 1 " in l)
    assert float(line.split("]")[1].split()[1]) == pytest.approx(8 / (1 + 15 * 7), abs=0.05)
    assert verdict(out).startswith("solved")


def test_legs_report_fails_a_single_death_and_wants_all_16_arenas(tmp_path, capsys):
    from spider import legs_report
    week = 604800.0
    for died, arenas, said in ((1, 16, "not solved"), (0, 15, "no verdict: fewer than 16 arenas")):
        judged_rows(tmp_path / "week.tsv", week, 3.0, 0, died=died, arenas=arenas)
        legs_report.main([str(tmp_path / "week.tsv")])
        assert verdict(capsys.readouterr().out).startswith(said)


def test_the_blows_upper_bound_is_poissons_exact_one():
    from spider import legs_report
    # No blow in 16 weeks: about 0.027 a day (task-and-progress.md).
    assert legs_report.poisson_upper(0, 16 * 7) == pytest.approx(0.0267, abs=0.0005)
