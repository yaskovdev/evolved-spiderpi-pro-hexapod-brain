from types import SimpleNamespace

import numpy as np

from spider import belief_return, belief_step, forage2d, world2d


def test_faults_change_only_wall_readings(monkeypatch):
    monkeypatch.setattr(forage2d, "WALL_LENS", True)
    monkeypatch.setattr(forage2d, "MATS", True)
    seeds = range(9000, 9064)
    rooms = [belief_return.Room(seeds, "wall", m) for m in belief_return.ERRORS]
    base, stuck, changing = rooms
    for key in ("hidden", "ghost"):
        fixed = getattr(stuck, key)
        assert fixed.any() and not fixed.all()
        assert np.all(fixed == fixed[0])
        np.testing.assert_array_equal(fixed[0], getattr(changing, key)[0])
        assert not np.all(fixed == getattr(changing, key))
    for t in (0, 1):
        a, b, c = [r.observe(t) for r in rooms]
        for k in (0, 2, 3, 4):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], c[k])
        assert np.any(a[1] != b[1])
        if t == 0:
            np.testing.assert_array_equal(b[1], c[1])
    for r in rooms:
        np.testing.assert_array_equal(r.body.radii, base.radii)
        for _ in range(40):
            r.body.move(np.tile([0., 1., 0.], (len(seeds), 1)))
        np.testing.assert_array_equal(r.body.pos, base.body.pos)


def test_integrate_only_command_and_gyro():
    from robot.floor_replay import live_brain

    odom = belief_return.Odometry(2, (live_brain.FORWARD, live_brain.BACK, live_brain.SIDE))
    poses = [live_brain.Pose(), live_brain.Pose()]
    for command, yaw in (([[1., 1., -.3], [.3, -.4, .7]], [.5, .25]),
                         ([[0., 0., 0.], [0., .25, -.5]], [.6, .2])):
        odom.walk(np.array(command), np.array(yaw))
        for j, pose in enumerate(poses):
            pose.walked(command[j], pose.heading, yaw[j], 1.)
            np.testing.assert_allclose(odom.pos[j], pose.pos, atol=1e-12)


def test_absent_echo_is_not_clear_or_an_independent_repeat():
    sample = np.array([[0., 0., 0., 1., 0., world2d.SONAR_MAX, *([forage2d.WALL_REACH] * forage2d.WALL_RAYS)]])

    def risk(h):
        return belief_step.evidence(.42, 0., h, forage2d.WALL_NEAR, np.full(2, np.inf))[0]

    unknown = risk(sample)
    sample[0, 5] = 1.
    assert risk(sample) < unknown
    sample[0, 5] = .42 - world2d.SONAR_X
    assert risk(sample) > unknown
    sample[0, 5] = np.nan
    sample[0, 6:] = forage2d.WALL_NEAR
    assert risk(sample) > unknown
    assert risk(np.repeat(sample, 6, axis=0)) == risk(sample)
    sample[0, 0] = belief_step.KEEP + .01
    assert risk(sample) == unknown


def test_slowing_can_still_hit_after_a_fast_step():
    def exposed(previous, forward):
        path = belief_step.sweep(np.array([0., previous, 0.]), 0., forward, 0.)
        return belief_step.exposure(path, np.array([[.46, 0.]]), np.ones(1), np.zeros(1))[0]

    assert exposed(0., 1.) > exposed(0., .5) == 0.
    assert exposed(1., .5) > exposed(1., 0.) == 0.


def test_tentative_turn_uses_the_mark_and_never_overrides_rest():
    from spider import mat_slam

    slam = mat_slam.MatSlam(2, 1)
    slam.count[:, 0] = 1
    slam.seen_last[:, 0] = 1.
    slam.first[:, 0] = [[1., -.3], [1., .3]]
    memory = SimpleNamespace(mat_slam=slam, pos=np.zeros((2, 2)), heading=np.zeros(2), now=1.)
    pose = belief_return.Odometry(2, (.188, .160, .088))
    senses = (np.full(2, 4.), np.full((2, 7), 2.), np.ones(2, bool), np.zeros(2), np.ones(2))
    o = belief_return.observation(0, pose, np.ones(2), np.zeros(2, bool), senses)
    proposed = np.array([[.5, 1., -.5, -1.], [0., 0., 0., 1.]])

    def decide(arm):
        return belief_step.Policy(2, arm).decide(o, SimpleNamespace(memory=memory), np.zeros((2, 3)), proposed)

    waiting, w = decide("wait")
    looking, l = decide("look")
    np.testing.assert_array_equal(w, l)
    np.testing.assert_array_equal(waiting, 0.)
    assert looking[0, 0] < 0. and not looking[0, 1:].any()
    assert not looking[1].any()
    np.testing.assert_array_equal(decide("slow")[0][0], [.5, .5, -.25])
    np.testing.assert_array_equal(decide("passive")[0], proposed[:, :3])


def test_stale_sensors_cannot_block_a_new_step():
    policy = belief_step.Policy(1, "passive")
    o = dict(time=1., pos=np.zeros((1, 2)), heading=np.zeros(1), reading=np.array([.25]),
             walls=forage2d.WALL_NEAR[None], frame_age=np.array([.51]), frame_fresh=np.ones(1, bool),
             sonar_fresh=np.zeros(1, bool))
    forward = np.array([0., 1., 0.])

    def step():
        return belief_step.choose(policy.record(o)[0], np.zeros(3), forward, np.full(2, np.inf),
                                  belief_step.SITES, forage2d.WALL_NEAR)

    assert step()[0] == 1.
    o["time"], o["sonar_fresh"] = 2., np.ones(1, bool)
    assert step()[0] < 1.


def test_only_a_requested_rest_counts_and_a_leg_contact_spoils_a_clean_landing():
    n = 3
    zeros = np.zeros((belief_return.LIMIT, n), int)
    asleep = zeros.astype(bool)
    asleep[10:, 1:] = True
    touch = zeros.copy()
    touch[6, 2] = 1
    pos = np.ones((n, 2))
    log = dict(asleep=asleep, disc=pos, end=pos, end_yaw=zeros[0], yaw=zeros, target=np.zeros((*zeros.shape, 2)),
               centres=pos[:, None], touch=touch, blows=zeros, impacts=zeros, hidden=zeros, ghost=zeros,
               cost=zeros, seen=zeros, changed=zeros, reason=zeros)
    timeout, clean, touched = belief_return.score(range(n), "post", "measured", "stock", log)
    assert timeout["timeout"] and not timeout["belly"] and not timeout["taken"]
    assert clean["clean"] and clean["belly"] and clean["taken"] > 0.
    assert touched["touch"] and touched["belly"] and not touched["clean"]
