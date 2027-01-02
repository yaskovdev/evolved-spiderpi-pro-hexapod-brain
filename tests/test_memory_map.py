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


def lie(flow, rate, seconds, start=0.5, switch=None, after=None, rng=None, contact=1.0, t0=0.0):
    """Lying on a mat seconds s (a decision a second), the battery rising at rate a s (after, from switch s on) and
    read with the judge's noise (forage2d.VOLTAGE_NOISE's 0.0106); returns EnergyFlow's verdicts."""
    told = []
    for t in range(int(seconds)):
        battery = start + rate * min(t, switch or t) + (after or 0.0) * max(t - (switch or t), 0)
        noise = 0.0106 * rng.normal() if rng is not None else 0.0
        told.append(flow(t0 + t, np.array([battery + noise]), np.array([contact]))[0])
    return np.array(told)


def test_energy_flow_holds_a_full_mat_charging_and_finds_an_emptied_one_by_the_voltage_alone():
    # The judge's rates (memory_map.FLOW_BLOCK): a full mat +4.65e-5 a s net of lying's drain, an emptied one -1.4e-5.
    held, found = 0, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        held += lie(memory_map.EnergyFlow(1), 4.65e-5, 3 * 3600, start=0.3, rng=rng).all()
        told = lie(memory_map.EnergyFlow(1), 4.65e-5, 1800, start=0.3, switch=900, after=-1.4e-5, rng=rng)
        assert told[:900].all()
        found.append(np.argmin(told) - 900)
        assert not told[900 + found[-1]:].any()  # held empty till the contact ends
    assert held == 20 and max(found) <= 2 * memory_map.FLOW_BLOCK


def test_energy_flow_is_none_off_a_mat_and_a_full_battery_that_cannot_rise_is_no_empty_mat():
    flow = memory_map.EnergyFlow(1)
    assert not lie(flow, 0.0, 60, contact=0.0).any()
    assert lie(flow, 0.0, 1200, start=0.99, t0=60).all()
    # A new contact starts afresh: the verdict is of the mat lain on now.
    flow = memory_map.EnergyFlow(1)
    assert not lie(flow, -1.4e-5, 600)[-1]
    lie(flow, 0.0, 5, contact=0.0, t0=600)
    assert lie(flow, 4.65e-5, 600, t0=605).all()
