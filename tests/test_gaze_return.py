import numpy as np

from spider import (bridge_return, forage2d, gaze_return, guard_return, near_view, post_return, recheck_return,
                    rim_return, slip_return, stride_return, world2d)


def test_combining_posts_and_slip_preserves_each_in_isolation(monkeypatch):
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", np.pi)
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., 0.08))
    monkeypatch.setattr(forage2d, "MISS", 0.45)
    monkeypatch.setattr(forage2d, "WALL_LENS", True)
    seeds = range(280000, 280016)
    table = np.stack(np.meshgrid(rim_return.X, rim_return.Y, indexing="ij"), axis=-1) * rim_return.STEP
    _, reference = guard_return.returns(seeds, "last", "full")
    _, joint = gaze_return.returns(seeds, "last", "full", False, table)
    assert reference["push"].any()
    for key in reference:
        np.testing.assert_array_equal(joint[key], reference[key])

    trial = rim_return.PixelTrial(len(seeds), 50, True, table)
    _, reference = near_view.returns(seeds, "rim50", True, trial=trial)
    _, joint = gaze_return.returns(seeds, "clear", "dual", True, table)
    assert (trial.remaining < 0.4).any() and reference["down"].any()
    for key in reference:
        np.testing.assert_allclose(joint[key], reference[key], rtol=0., atol=1e-10)


def test_stationary_glance_pays_both_moves_and_restores_the_forward_view():
    table = np.full((len(rim_return.X), len(rim_return.Y), 2), np.nan)
    table[rim_return.X.index(16), rim_return.Y.index(0)] = [0.39, 0.]
    for mode in ("glance", "blank"):
        trial = gaze_return.Gaze(1, mode, False, table)
        scene = gaze_return.Scene([12], "clear", trial)
        for t in range(7):
            distance = 0.4 if t in (2, 3) else 0.7
            visible = distance >= trial.near(t)[:, 0]
            seen, _, _, _ = trial.view(t, (visible, np.zeros(1), np.array([distance]), np.zeros(1, int)))
            assert seen[0] == (t in (0, 5, 6) or (t in (2, 3) and mode == "glance"))
            command = np.array([[0., 1., 0., -1.]])
            trial.act(t, np.ones(1, bool), np.array([[0.4, 0.]]), command)
            scene.echo = np.array([4.])
            scene.walls = np.full((1, forage2d.WALL_RAYS), 2.)
            pos = np.array([[0.15 * max(0, t - 5), 0.]])
            scene.act(t, pos, np.zeros(1), np.zeros(1, bool), command)
            assert np.isfinite(scene.walls).all() == (t in (0, 5, 6))
            assert command[0, 1] == int(t >= 5)


def test_empty_glance_carries_the_last_point_not_the_old_vector_and_not_for_another_view():
    trial = gaze_return.Gaze(3, "glance_hold", False, None)

    def observe(t, x, seen, valid):
        pos = np.tile([x, 0.], (3, 1))
        local = np.where(np.array(valid)[:, None], [1., 0.] - pos, np.nan)
        return trial.finish(t, pos, None, np.array(seen), None, None, local, np.array(valid))

    observe(0, 0., [True] * 3, [True] * 3)
    trial.start[:] = [2, 2, -1]
    observe(4, 0.2, [False, True, False], [True] * 3)
    vector, use = observe(13, 0.75, [False] * 3, [False, True, False])
    assert use.tolist() == [True, True, False]
    np.testing.assert_allclose(vector[0], [0.25, 0.])
    assert trial.held[13].tolist() == [True, False, False]
    _, use = observe(17, 0.9, [False] * 3, [False] * 3)
    assert use.tolist() == [True, False, False]
    assert not observe(18, 0.9, [False] * 3, [False] * 3)[1].any()


def test_continuous_tilt_cannot_certify_free_floor_with_a_missing_echo():
    for mode in ("dual", "tilt"):
        trial = gaze_return.Gaze(1, mode, False, None)
        trial.start[:] = 0
        scene = gaze_return.Scene([12], "clear", trial)
        scene.echo = np.array([4.])
        scene.walls = np.full((1, forage2d.WALL_RAYS), 2.)
        command = np.array([[0., 1., 0., -1.]])
        scene.act(2, np.zeros((1, 2)), np.zeros(1), np.zeros(1, bool), command)
        assert command[0, 1] == int(mode == "dual")


def test_pause_contact_separates_a_first_hit_after_restart_from_a_continuing_contact():
    push = np.zeros((10, 4))
    push[1, 0] = 0.3
    push[2:8] = 0.4
    push[7, :2] = 0.5
    push[:7, 1] = 0.
    track = dict(time=np.broadcast_to(np.arange(10)[:, None], push.shape), start=np.array([2, 2, -1, 3]),
                 push=push, changed=np.zeros_like(push))
    timing = bridge_return.phases(track, None)
    assert timing["new_hit"].tolist() == [False, True, False, False]
    assert timing["repeat_hit"].tolist() == [True, False, False, False]
    assert timing["unpaused"].tolist() == [0., 0., 2.4, 0.]
    assert timing["before"].tolist() == [0.3, 0., 0., 0.4]
    assert timing["during"].tolist() == [2., 0., 0., 2.]
    assert timing["after"].tolist() == [0.5, 0.5, 0., 0.]


def test_slip_removes_a_would_be_hit_but_not_a_post_the_shorter_step_still_reaches():
    posts = np.array([[[2.815, 0.]], [[2.810, 0.]]])
    body = world2d.Discs([8, 9], 1, arena=(np.full(2, 16.), posts, np.full((2, 1), 0.025)))
    body.heading[:] = 0.
    body.pos[:] = [2.5, 0.]
    body.gains[:] = 1.
    body.drift[:] = 0.
    body.lag = world2d.DT
    trial = gaze_return.Gaze(2, "plain", True, None)
    scene = gaze_return.Scene([8, 9], "last", trial)
    before = body.pos.copy()
    assert body.move(np.array([[0., 1., 0.], [0., 1., 0.]])).all()
    step = scene.walked(0, body, np.zeros(2, bool), np.zeros(2), before)
    full = world2d.FORWARD * world2d.DT
    np.testing.assert_allclose(body.pos[:, 0] - 2.5, [0.35 * full, 0.005])
    np.testing.assert_allclose(scene.log["push"][0], [0., world2d.DT])
    np.testing.assert_allclose(step[:, 0], [full, full])


def test_step_measurement_switches_at_restart_independently_for_each_glance():
    predicted = np.tile([0.1, 0.04], (3, 1))
    actual = np.tile([0.02, -0.02], (3, 1))
    start = np.array([1, 2, -1])
    early = stride_return.Meter(3, "through")(6, start, predicted, actual)
    late = stride_return.Meter(3, "restart")(6, start, predicted, actual)
    np.testing.assert_array_equal(early, [predicted[0], actual[1], actual[2]])
    np.testing.assert_array_equal(late, [actual[0], predicted[1], predicted[2]])
    np.testing.assert_allclose(stride_return.Meter(3, "half")(6, start, predicted, actual),
                               np.tile([0.06, 0.01], (3, 1)))


def test_measuring_translation_cannot_undo_the_collision_or_the_slip():
    def run(meter):
        posts = np.array([[[2.810, 0.]], [[3.6, 0.]]])
        body = world2d.Discs([8, 9], 1, arena=(np.full(2, 16.), posts, np.full((2, 1), 0.025)))
        body.heading[:] = 0.
        body.pos[:] = [2.5, 0.]
        body.gains[:] = 1.
        body.drift[:] = 0.
        body.lag = world2d.DT
        scene = gaze_return.Scene([8, 9], "last", gaze_return.Gaze(2, "full", True, None), meter=meter)
        before = body.pos.copy()
        body.move(np.array([[0., 1., 0.], [0., 1., 0.]]))
        step = scene.walked(0, body, np.zeros(2, bool), np.zeros(2), before)
        return step, body.pos - before, scene.log["push"][0]

    reported, motion, hits = run(None)
    meter = stride_return.Meter(2, "meter")
    measured, new_motion, new_hits = run(meter)
    np.testing.assert_array_equal(new_motion, motion)
    np.testing.assert_array_equal(new_hits, hits)
    np.testing.assert_array_equal(measured, motion)
    assert hits.tolist() == [world2d.DT, 0.] and (reported[:, 0] > motion[:, 0]).all()
    np.testing.assert_allclose(meter.change[0], np.linalg.norm(reported - motion, axis=1))


def test_exact_post_is_body_relative_only_after_evidence_and_never_clears_a_blind_stop():
    for arm in post_return.ARMS:
        trial = gaze_return.Gaze(2, "glance_hold", False, None)
        scene = post_return.KnownPost([4, 5], "way", trial, "narrow", None, arm=arm)
        body = world2d.Discs([4, 5], 1, arena=scene.arena)
        body.heading[:] = np.pi / 2.
        body.pos[:] = scene.posts[:, 0] - [0.1, 0.5]
        odom = np.zeros_like(body.pos)

        def read(t, echo=4.):
            scene.observe(body)
            scene.walls.fill(np.nan)
            scene.echo = np.array([echo, 4.])
            return scene.constraints(t, odom, np.zeros(2), np.zeros(2, bool))

        assert not read(0)[0].any()
        points, stop = read(1, 0.4)
        radius = 0.33 if arm == "room" else 0.305
        np.testing.assert_allclose(points[0, 0], [0.5, -0.1, radius])
        assert stop.tolist() == [False, True] and not points[1].any()
        body.pos[:, 1] += 0.05
        points, stop = read(4)
        assert stop.all() and not points[1].any()
        if arm == "active":
            assert not points[0].any()
        else:
            np.testing.assert_allclose(points[0, 0], [0.45, -0.1, radius])


def test_recheck_defers_lying_only_after_one_interval_back_in_view_and_with_time_to_restart():
    trial = recheck_return.Recheck(4, "again", False, None)
    trial.start[:] = [0, 0, 1, -1]
    trial.expiring = np.array([False, True, False, False])
    vector = np.array([[0.12, 0.16], [0.35, 0.], [0.15, 0.], [0.10, 0.]])

    def lie(t):
        commands = np.tile([0., 0., 0., 1.], (4, 1))
        trial.act(t, np.ones(4, bool), vector, commands)
        return commands[:, 3] > 0

    assert not (trial.trigger >= 0).any() and lie(5)[:2].all()
    assert lie(6).tolist() == [False, False, True, True]
    assert trial.trigger.tolist() == [6, 6, -1, -1]
    assert [t for t in range(6, 12) if trial.forward(t)[0]] == [6, 11]
    assert [t for t in range(6, 12) if trial.down(t)[0]] == [8, 9]
    assert lie(11)[:2].all()
    trial.start[3] = 45
    assert lie(55).all() and trial.trigger[3] == -1


def test_recheck_keeps_both_deadlines_until_a_new_sighting_and_carries_in_odometry():
    trial = recheck_return.Recheck(3, "again", True, None)
    trial.start[:] = 2
    trial.last_seen[:] = [0, 4, 4]
    trial.trigger[:] = 15
    trial.point[:] = [1., 0.]

    def observe(t, seen=False):
        reading = np.array([False, False, seen])
        pos = np.tile([t / 25, 0.], (3, 1))
        valid = (t - trial.last_seen <= 12) | reading
        local = np.where(valid[:, None], [1., 0.] - pos, np.nan)
        return trial.finish(t, pos, None, reading, None, None, local, valid)

    observe(16)
    assert trial.expiring.tolist() == [False, True, True]
    observe(17, True)
    assert trial.expiring.tolist() == [True, False, False]
    local, use = observe(21)
    assert use.all() and trial.expiring.tolist() == [False, True, False]
    np.testing.assert_allclose(local[:, 0], 0.16)
    assert observe(22)[1].tolist() == [True, False, True]
    assert trial.expiring.tolist() == [True, False, False]
    assert observe(29)[1].tolist() == [False, False, True]
    assert not observe(30)[1].any()


def test_once_is_the_original_glance_and_a_blank_recheck_hides_only_the_second_view(monkeypatch, tmp_path):
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", np.pi)
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., 0.08))
    monkeypatch.setattr(forage2d, "MISS", 0.45)
    monkeypatch.setattr(forage2d, "WALL_LENS", True)
    seeds = range(280000, 280032)
    table = np.stack(np.meshgrid(rim_return.X, rim_return.Y, indexing="ij"), axis=-1) * rim_return.STEP
    _, original = slip_return.approach(seeds, "clear", "long", table, "glance_hold", "glance")
    rows = list(recheck_return.compare(seeds, "clear", "long", "ordinary", table, tmp_path))
    with np.load(tmp_path / "ordinary-clear-long-once.npz") as once:
        for k in original:
            np.testing.assert_array_equal(once[k], original[k])
    assert any(r["arm"] == "blank" and r["readings"] and r["paused"] for r in rows)
    assert not any(r["second_readings"] for r in rows if r["arm"] != "again")
    assert any(r["shift"] for r in rows if r["arm"] == "again")
