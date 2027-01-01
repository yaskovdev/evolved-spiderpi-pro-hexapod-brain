"""exp465's breakdown (spider/legs_deaths.py)."""
import numpy as np

from spider import forage2d


def test_posts_are_told_apart_as_walls_furniture_and_chairs(monkeypatch):
    from spider import flat, legs_deaths
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setenv("SPIDER_CHAIRS", "3")
    (_, centres, radii), _, _, _ = flat.arena(flat.load("worlds/flat.json"), 2000000, 4)
    kind = legs_deaths.kinds(centres, radii, "worlds/flat.json")
    assert (kind == "chairs").sum() == 12 and (kind[-12:] == "chairs").all()
    assert (kind == "furniture").sum() > 0 and (kind == "walls").sum() > (kind == "furniture").sum()
    assert not (kind == "other").any()


def judged_rows(path, seconds, score, blows, kind="held out"):
    """A legs table (body3d teacher --each's columns) of 16 arenas a flat and world in two flats."""
    import csv
    columns = ("seed", "flat", "world", "fell", "score", "lived", "died", "dockings", "touching", "asleep", "blows",
               "touching_awake", "seconds", "blow_price", "touch_price")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(list(columns) + [f"flat_{c}" for c in columns[4:]])
        for flat in ("worlds/flat.json", "worlds/train/1.json"):
            for world in ("nominal", "robust"):
                for k in range(16):
                    seed = (3000000 if kind == "held out" else 2000100) + k
                    one = [score + 0.1 * (k % 4), seconds, 0, 10, 5.0, 100.0, blows, 5.0, seconds, 1.0, 0.006]
                    w.writerow([seed, flat, world, 0] + one + one)


def test_legs_report_gives_no_verdict_on_2_hour_lives(tmp_path, capsys):
    from spider import legs_report
    judged_rows(tmp_path / "short.tsv", 7200.0, 3.0, 0)
    legs_report.main([str(tmp_path / "short.tsv")])
    out = capsys.readouterr().out
    assert "no verdict" in out and "solved" not in out


def test_legs_report_solves_only_a_weeks_lives_clear_of_0_and_of_a_blow_a_day(tmp_path, capsys):
    from spider import legs_report
    week = 604800.0
    for score, blows, kind, said in ((3.0, 0, "held out", "solved (provisional"),
                                     (3.0, 14, "held out", "not solved"),
                                     (-0.5, 0, "held out", "not solved"),
                                     (3.0, 0, "training", "no verdict: no test arenas")):
        judged_rows(tmp_path / "week.tsv", week, score, blows, kind)
        legs_report.main([str(tmp_path / "week.tsv")])
        assert capsys.readouterr().out.strip().splitlines()[-1].startswith(said)
