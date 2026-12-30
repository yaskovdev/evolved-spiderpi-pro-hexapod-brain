import mujoco
import numpy as np

from robot import return_body


def body(layout, condition="ordinary"):
    start = dict(dx=1., dy=0., heading=0.)
    return return_body.Body(return_body.Room(start, return_body.FIRST, layout, condition))


def place(b, part, surface, inset=0.):
    b.d.qpos[:2] += b.d.geom(surface).xpos[:2] - b.d.geom(part).xpos[:2] - [inset, 0.]
    b.d.qvel[:] = 0.
    mujoco.mj_forward(b.m, b.d)
    b.contacts()


def test_silent_furniture_is_absent_only_from_sonar():
    heard, silent = body("chair"), body("chair", "silent")
    assert heard.echo() < silent.echo() == body("clear").echo()
    for b in (heard, silent):
        assert not b.touch[0]
        place(b, "lf_foot", "arena_leg0", .01)
        assert b.touch[0] and b.m.geom(b.touch[0] - 1).name in ("lf_foot", "lf_tibia")
        assert b.obstacle == "leg0"
        assert not b.belly[0]


def test_short_start_keeps_the_chair_off_the_mat_without_moving_the_goal():
    for i, condition in enumerate(("ordinary", "silent", "fixed")):
        room = return_body.Room(dict(dx=.86, dy=0., heading=0.), return_body.FIRST + i, "chair", condition)
        centres = room.centres[0, :-1]
        gap = np.linalg.norm(centres - room.disc, axis=1) - room.radii[0, :-1] - return_body.landing.DISC
        np.testing.assert_allclose(gap.min(), .001)
        np.testing.assert_allclose(np.ptp(centres, axis=0), [.38, .40])
        b = return_body.Body(room)
        np.testing.assert_allclose(b.d.geom("mat").xpos[:2], [.86, 0.])
        assert b.m.geom("mat").id not in b.d.contact.geom


def test_reversed_batch_mirrors_furniture_without_reversing_the_measured_heading():
    start = dict(dx=.84, dy=.2, heading=33.)
    for layout in ("chair", "wall"):
        for i in (2, 17, 36):
            old, new = (return_body.Room(start, seed + i, layout, "ordinary")
                        for seed in (return_body.FIRST, return_body.REVERSED))
            np.testing.assert_array_equal(old.initial, new.initial)
            np.testing.assert_array_equal(old.centres * [1., -1.], new.centres)
            assert new.offset == -old.offset


def test_only_a_loaded_belly_counts_and_the_mat_is_not_an_obstacle():
    b = body("clear")
    place(b, "lf_foot", "mat")
    assert b.m.geom("mat").id in b.d.contact.geom
    assert b.settle() == 0. and not b.touch.any()
    for condition in ("ordinary", "fixed"):
        b = body("clear", condition)
        place(b, "body", "mat")
        assert not b.belly[0]
        assert b.settle() >= .5 and not b.touch.any()


def test_moving_the_mat_updates_both_visual_targets_without_moving_furniture():
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "chair", "ordinary")
    q = return_body.Body(room).d.qpos.copy()
    initial = room.body.centres.copy()
    q[25:] = [.08, .025]
    room.view(0, q)
    np.testing.assert_allclose(room.disc, [[1.08, .025]])
    np.testing.assert_array_equal(room.body.centres[:, -1], room.disc)
    np.testing.assert_array_equal(room.body.centres[:, :-1], initial[:, :-1])


def test_a_foot_load_changes_slide_resistance_only_for_the_floor_contact_model():
    def displacement(friction, load):
        room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
        room.mat_friction = friction
        b = return_body.Body(room)
        force = b.d.xfrc_applied[b.m.body("mat").id]
        force[2] = -load
        mujoco.mj_step(b.m, b.d, nstep=50)
        force[0] = .8
        mujoco.mj_step(b.m, b.d, nstep=100)
        return b.d.qpos[25]

    old = displacement(None, 0.)
    assert .039 < old < .042 and old == displacement(None, 5.)
    assert abs(displacement(.34, 0.) - old) < .001
    assert abs(displacement(.34, 5.)) < .0001
    assert abs(displacement(.68, 0.)) < .0001


def test_ground_support_of_the_mat_is_neither_an_obstacle_nor_a_belly_hit():
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    room.mat_friction = .34
    b = return_body.Body(room)
    assert b.m.geom("mat").id in b.d.contact.geom
    b.contacts()
    assert not b.touch.any() and not b.belly.any()
    place(b, "body", "mat")
    assert b.settle() >= .5 and not b.touch.any()
