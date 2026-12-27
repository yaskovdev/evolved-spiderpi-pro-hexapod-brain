import math

import numpy as np

from spider import memory_map
from spider.memory_map import CELL, LIMIT, SONAR_X, MemoryMap


def senses(**changes):
    o = {"time": 10.0, "pos": [[0.0, 0.0]], "heading": [0.0], "reading": [memory_map.SONAR_MAX], "battery": [0.9],
         "bearing": [0.0], "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]]}
    o.update(changes)
    return o


def test_a_sonar_echo_ahead_maps_an_obstacle_at_its_range_and_free_floor_before_it():
    memory = MemoryMap(1)
    memory.update(senses(reading=[1.0]))
    echo = SONAR_X + 1.0
    assert memory.occupied(echo, 0.0)
    assert memory.free(echo / 2, 0.0) and not memory.occupied(echo / 2, 0.0)
    assert memory.occupancy(echo + 0.5, 0.0) == 0.0  # past the echo the sonar tells nothing
    assert memory.free(0.0, 0.0)  # where it stands


def test_a_tag_seen_puts_its_plate_in_mats_out_from_its_wall_and_lit():
    memory = MemoryMap(1)
    memory.update(senses(heading=[math.pi / 2], which=[1], bearing=[0.0], distance=[1.5], normal=[[0.0, -1.0]],
                         dock_out=0.4))
    (mat,) = memory.mats()
    # The tag 1.5 m ahead of the camera, on a wall facing the robot; the plate 0.4 m out from it.
    assert mat["which"] == 1 and mat["lit"] and mat["misses"] == 0.0
    assert math.isclose(mat["x"], 0.0, abs_tol=1e-9)
    assert math.isclose(mat["y"], memory_map.CAMERA_X + 1.5 - 0.4)
    assert math.isclose(mat["facing"], math.pi / 2)


def test_the_way_goes_round_a_wall_the_map_holds():
    memory = MemoryMap(1)
    memory.update(senses())
    length, direction, crossed = memory.path((2.0, 0.0))
    assert math.isclose(length, 2.0) and math.isclose(direction, 0.0, abs_tol=1e-9)
    grid = memory.grid()
    i = int((1.0 + memory_map.EXTENT) / CELL)
    for y in np.arange(-0.6, 0.6, CELL / 2):
        grid[i, int((y + memory_map.EXTENT) / CELL)] = LIMIT
    assert memory.occupied(1.0, 0.0)
    length, direction, crossed = memory.path((2.0, 0.0))
    assert crossed == 0 and length > 2.4 and abs(direction) > 0.3
