import math

import numpy as np
import pytest

from robot import enclosure_pairs, enclosure_trial as trial


def rooms(mode):
    seed = trial.FIRST
    return [trial.scene((f"view-mid-{mode}", trial.layout(seed, cell), seed)) for cell in trial.CELLS]


def test_expanding_the_enclosure_moves_neither_the_goal_nor_the_camera_error_field():
    near, mute, large, far_mute = rooms("both")
    for room in (mute, large, far_mute):
        np.testing.assert_array_equal(room.initial_disc, near.initial_disc)
        np.testing.assert_array_equal(room.centres, near.centres)
        np.testing.assert_array_equal(room.camera.error, near.camera.error)
        np.testing.assert_array_equal(room.camera.miss, near.camera.miss)
        np.testing.assert_array_equal(room.missed_posts, near.missed_posts)
        np.testing.assert_array_equal(room.ghost, near.ghost)
    assert near.half[0] == near.initial_disc[0] + .5 < large.half[0]
    for room in (near, large):
        world = room.physics()
        wall = world.geom("arena_x1")
        assert wall.pos[0] - wall.size[0] == room.body.half[0] == room.half[0]
        np.testing.assert_array_equal(world.body("mat").pos[:2], room.initial_disc)


def test_an_absorbing_wall_does_not_remove_the_post_or_change_the_collision_model():
    a, b, c, d = [trial.sounder(room, 1) for room in rooms("ordinary")]

    def reading(body, yaw):
        body.d.qpos[3:7] = math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)
        return body.echo()

    for loud, quiet in ((a, b), (c, d)):
        for attr in ("geom_pos", "geom_size", "geom_group", "geom_contype", "geom_conaffinity"):
            np.testing.assert_array_equal(getattr(loud.m, attr), getattr(quiet.m, attr))
        x, y = loud.m.geom("arena_leg0").pos[:2] - loud.d.qpos[:2]
        at_post = math.atan2(y, x)
        assert reading(loud, at_post) == reading(quiet, at_post) < math.hypot(x, y)
    assert reading(a, math.pi) < reading(c, math.pi) < 4.
    assert reading(b, math.pi) == reading(d, math.pi) == 4.


def test_muting_cannot_change_a_command_through_a_raw_echo_that_was_not_delivered():
    a = dict(q=np.zeros((51, 27)), signal=np.zeros((11, 6)), decision=np.zeros((2, 18)),
             touch=np.zeros(1000), belly=np.zeros(1000), action=np.zeros((50, 4)))
    a["decision"][:, 0] = [25., 50.]
    b = {k: v.copy() for k, v in a.items()}
    b["action"][25:, 0] = .1
    b["signal"][3, 4] = 1.7
    row = dict(stop="timeout")
    with pytest.raises(ValueError, match="without a changed report"):
        enclosure_pairs.motion(a, b, row, row, True)
    b["signal"][4, 3] = 1.7
    result = enclosure_pairs.motion(a, b, row, row, True)
    assert result["first_echo"] == 20 and result["first_action"] == 25 and result["before_contact"]
    a["touch"][499] = b["touch"][499] = 1
    assert not enclosure_pairs.motion(a, b, row, row, True)["before_contact"]


def test_the_farther_room_can_change_a_command_through_visible_walls_without_an_echo():
    a = dict(q=np.zeros((51, 27)), signal=np.zeros((11, 6)), decision=np.zeros((2, 18)),
             touch=np.zeros(1000), action=np.zeros((50, 4)))
    a["decision"][:, 0] = [25., 50.]
    b = {k: v.copy() for k, v in a.items()}
    b["action"][25:, 1] = .2
    row = dict(stop="timeout")
    with pytest.raises(ValueError, match="before a changed range"):
        enclosure_pairs.motion(a, b, row, row, False)
    b["decision"][0, 5] = 1.2
    result = enclosure_pairs.motion(a, b, row, row, False)
    assert result["first_sector"] == result["first_action"] == 25 and result["first_echo"] is None


def test_a_wall_hit_can_move_the_robot_before_it_reacts_but_is_not_an_early_warning():
    a = dict(q=np.zeros((51, 27)), signal=np.zeros((11, 6)), decision=np.zeros((2, 18)),
             touch=np.zeros(1000), action=np.zeros((50, 4)))
    a["decision"][:, 0] = [25., 50.]
    b = {k: v.copy() for k, v in a.items()}
    a["touch"][499] = 1
    a["q"][25:, 0] = .1
    a["signal"][5:, 3] = .1
    a["decision"][0, 4] = .1
    a["action"][25:, 0] = .1
    row = dict(stop="timeout")
    result = enclosure_pairs.motion(a, b, row, row, False)
    assert result["first_action"] == 25 and result["first_touch_sample"] == 499
    assert result["changed"] and not result["before_contact"]
    assert result["first_echo"] is result["first_sector"] is None
    a["q"][24, 0] = .1
    with pytest.raises(AssertionError):
        enclosure_pairs.motion(a, b, row, row, False)


def test_an_absorbing_room_with_silent_posts_has_no_range_even_when_facing_the_nearest_leg():
    for room in rooms("silent")[1::2]:
        body = trial.sounder(room, 1)
        x, y = body.m.geom("arena_leg0").pos[:2] - body.d.qpos[:2]
        a = math.atan2(y, x) / 2
        body.d.qpos[3:7] = math.cos(a), 0., 0., math.sin(a)
        assert body.echo() == 4.


def test_paired_report_keeps_the_unoffered_control_and_checks_contact_order(tmp_path):
    from robot.mat_replay import write

    seed = trial.FIRST
    groups, tracks = {}, {}
    for cell in trial.CELLS:
        rows = groups[cell] = {}
        traces = tracks[cell] = {}
        for arm in trial.prior.CONTROLS:
            rows[arm] = dict(arm=arm, stop="timeout", hit="0", clean="0", touch="0", first_s="")
            traces[arm] = dict(q=np.zeros((26, 27)), action=np.zeros((25, 4)), decision=np.empty((0, 18)),
                               signal=np.zeros((6, 6)), touch=np.zeros(500), belly=np.zeros(500))
    for cell in ("near-echo", "large-echo"):
        groups[cell]["spinhold"].update(first_s=".1", touch="1")
        track = tracks[cell]["spinhold"]
        track["touch"][50] = 1
        track["signal"][0, 3] = .8
        track["action"][:, 1] = 1.
    events = list(enclosure_pairs.switches("both", seed, groups, tracks))
    joined = {("view-mid-both", trial.layout(seed, c), seed):
              {**rows, **dict.fromkeys(trial.prior.EXTRA, rows["spinhold"])} for c, rows in groups.items()}
    path = tmp_path / "switches.tsv"
    write(path, events)
    totals = enclosure_pairs.motion_totals(enclosure_pairs.checked_events(tmp_path, joined))
    finish, = [r for r in totals if r["condition"] == "both" and r["arm"] == "finish"
               and r["base"] == "near-echo" and r["cell"] == "near-mute"]
    assert finish["echo_only"] == finish["removed_touch"] == 1
    write(path, events[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        list(enclosure_pairs.checked_events(tmp_path, joined))
    next(r for r in events if r["before_contact"])["first_action"] = 5
    write(path, events)
    with pytest.raises(ValueError, match="chronology"):
        list(enclosure_pairs.checked_events(tmp_path, joined))
