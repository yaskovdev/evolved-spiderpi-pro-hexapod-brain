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
