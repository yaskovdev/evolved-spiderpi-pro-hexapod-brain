"""The flats' worlds (spider/flat.py)."""
import glob
import os
from types import SimpleNamespace

import numpy as np

from spider import forage2d


def test_every_tag_is_seen_from_its_plate():
    # A tag could hang inside a post (where one touches its face, or at the outline's outer corners) or behind a box
    # standing against its wall, and the camera never saw it: flat 4's arena 2000005 had one.
    for path in ["worlds/flat.json", *sorted(glob.glob("worlds/train/*.json"))]:
        os.environ["SPIDER_FLAT"] = path
        try:
            (_, centres, radii), tags, normals = forage2d.world(list(range(2000000, 2000016)), 4, True)
        finally:
            del os.environ["SPIDER_FLAT"]
        n, foods = tags.shape[:2]
        eye = (tags + (forage2d.DOCK - forage2d.CAMERA_X) * normals).reshape(-1, 2)
        heading = np.arctan2(-normals[..., 1], -normals[..., 0]).ravel()
        discs = SimpleNamespace(pos=eye - forage2d.CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], -1),
                                heading=heading, centres=np.repeat(centres, foods, 0), radii=np.repeat(radii, foods, 0))
        never_missed = SimpleNamespace(random=lambda shape: np.ones(shape))
        seen, _, _, which = forage2d.camera(discs, np.repeat(tags, foods, 0), np.repeat(normals, foods, 0),
                                            np.zeros((n * foods, foods), bool), never_missed)
        assert seen.all() and (which == np.tile(np.arange(foods), n)).all(), path


def test_a_flat_that_cannot_keep_its_tags_out_of_sight_says_so(capsys):
    # The world audit (experiment 129): with apart, a flat whose every draw has a tag in another's sight keeps the
    # last one; it used to say nothing.
    from spider import flat
    _, tags, _, _ = flat.arena(flat.load("worlds/flat.json"), 2000000, 4, apart=lambda tags, normals: True)
    assert len(tags) == 4
    assert "note: arena 2000000: no draw of 4 tags had them out of each other's sight" in capsys.readouterr().err
