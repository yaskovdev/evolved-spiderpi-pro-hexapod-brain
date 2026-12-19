"""The blows' contact and whether the brain's map held it (spider/blows.py)."""
import math

import numpy as np

from spider import blows, fast_reflex, world2d


def test_the_contact_is_put_in_the_brains_frame_and_found_on_its_map():
    # A post of 0.1 m at (1, 0), the body touching it from the left; the walls 5 m away.
    centres, radii = np.array([[1.0, 0.0], [3.0, 3.0]]), np.array([0.1, 0.0])
    pos = np.array([1.0 - 0.1 - world2d.RADIUS, 0.0])
    point, struck, gap = blows.contact(pos, 5.0, centres, radii)
    assert struck == "post" and abs(gap) < 1e-9 and np.allclose(point, [0.9, 0.0])
    wall, struck, _ = blows.contact(np.array([4.0, 4.6]), 5.0, centres, radii)
    assert struck == "walls" and np.allclose(wall, [4.0, 5.0])
    # The brain holds it stands 2 m further down, turned a quarter left: the contact, still straight ahead of it, is
    # above where it holds it stands.
    mine = blows.to_brain(point, np.array([*pos, 0.0]), np.array([pos[0], pos[1] - 2.0, math.pi / 2]))
    assert np.allclose(mine, [pos[0], -2.0 + point[0] - pos[0]])
    grid = np.zeros(fast_reflex.GRID * fast_reflex.GRID)
    grid[fast_reflex.cell(mine[0] + 0.1, mine[1])[0]] = fast_reflex.LIMIT
    held, distance = blows.on_map(blows.near_cells(grid, *mine), mine)
    assert held and distance < 0.15
    held, distance = blows.on_map(blows.near_cells(grid, *point), point)
    assert not held and math.isinf(distance)
