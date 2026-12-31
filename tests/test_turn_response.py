from itertools import product

import numpy as np
import pytest

from robot import turn_inputs, turn_response, turn_transfer


def test_turn_delay_does_not_delay_translation_or_wrap_from_the_end_of_the_recording():
    command = np.array([[1., 0., .4], [-.5, -.2, .3], [0., .5, .4], [1., -.3, 0.]])
    adjusted = turn_response.transform(command, .9, 2)
    np.testing.assert_array_equal(adjusted[:, 0], [0., 0., .9, -.45])
    np.testing.assert_array_equal(adjusted[:, 1:], command[:, 1:])
    np.testing.assert_array_equal(command[:, 0], [1., -.5, 0., 1.])
    np.testing.assert_array_equal(turn_response.transform(command, .9, 5)[:, 0], 0.)
    np.testing.assert_array_equal(turn_response.transform(command, 1., 0), command)


def test_choose_one_transform_across_all_turns_with_shortest_delay_first_on_ties():
    grid = []
    for gain, delay in product(turn_response.GAINS, turn_response.DELAYS):
        loss = 1. if (gain, delay) in ((1., 4), (.9, 2), (.925, 2), (.875, 0), (.9, 0)) else 2.
        grid.append(dict(gain=gain, delay=delay, mae=loss, **dict.fromkeys(turn_inputs.PARTS, loss)))
    models = turn_response.select(reversed(grid))
    assert models["both"] == models["gain"] == (.9, 0)
    assert models["delay"] == (1., 4)
    with pytest.raises(ValueError, match="incomplete"):
        turn_response.select(grid[1:])
    grid[0][turn_inputs.PARTS[0]] = 0.
    with pytest.raises(ValueError, match="invalid"):
        turn_response.select(grid)


def test_heading_change_counts_the_turn_before_the_first_scored_reading():
    path = np.array([[0., 0., a] for a in (174., 178., -176., -145., -81.)])
    np.testing.assert_allclose(turn_response.angles(path, np.array([2, 4])), [10., 105.])


def test_phone_uses_each_starting_axis_and_does_not_extend_a_short_walk():
    track = np.array([[1., 1., 1., 90.], [4., 1., 1.3, 110.]])
    poses = np.zeros((101, 3))
    poses[25] = (7., 2., -90.)
    poses[100] = (7., 1.7, -70.)
    key = dict(group="reset", turn="return", seed=1)
    rows = list(turn_transfer.phone(key, dict(body=poses), track, {}))
    assert [r["shift"] for r in rows] == [0., -.1]
    assert rows[0]["walk"] == "return" and rows[0]["turn"] == 20.
    assert rows[0]["error_cm"] < 1e-10 and rows[0]["error_deg"] == 0.
    assert rows[1]["error_cm"] == pytest.approx(30.)
