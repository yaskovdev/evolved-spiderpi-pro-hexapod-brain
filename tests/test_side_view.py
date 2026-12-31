import numpy as np

from robot import side_view as side


def test_reversal_keeps_the_original_frame_and_requires_the_terminal_fix_on_all_clocks():
    t = np.arange(-2, 23) / 10
    track = np.column_stack((t, np.zeros_like(t), .05 * (1 - abs(t - 1)), np.zeros_like(t)))
    command = np.zeros((51, 3))
    command[:, 2] = np.where(np.arange(51) < 25, .5, -.5)
    a, b, joined = side.windows(track, command)
    assert [r[1] for r in (a, b, joined)] == ["side", "side", "switch"]
    np.testing.assert_allclose(joined[-1][0, [0, 25, 50], 1], [0., .05, 0.])
    np.testing.assert_allclose(b[-1][0, -1, 1], -.05)
    assert len(list(side.windows(track[t <= 2.], command))) == 1
    assert len(list(side.windows(track, command[:-1]))) == 1


def test_rotation_about_body_moves_beam_even_with_no_translation():
    path = np.zeros((26, 3))
    path[5:, 2] = np.pi / 2
    rows = list(side.compare({}, [.5], np.zeros((3, 26, 3)), {"turn": path}))
    assert [r["tick"] for r in rows[:5]] == [5, 10, 15, 20, 25]
    np.testing.assert_allclose([rows[0][k] for k in ("lateral_mm", "origin_mm", "point_mm")],
                               np.sqrt(2) * np.array([0., 115., 515.]))


def test_side_rms_does_not_give_more_weight_to_a_long_walk():
    rows = []
    for walk, values in (("a", (0., 0., 30., 40.)), ("b", (5.,))):
        for x in values:
            rows.append(dict(group="reset", kind="side", walk=walk, shift=0., scale=1., gap=.2, method="gait",
                             final=True, lateral_mm=x, point_mm=x * 2, heading_deg=0., origin_mm=x,
                             reference_mm=0., along_mm=x))
    _, (total,) = side.summarize(rows)
    assert total["lateral_mm"] == 15.
    assert (total["far_side"], total["far_point"]) == (2, 2)
