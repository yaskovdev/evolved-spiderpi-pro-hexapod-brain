"""forage2d's helpers that read run's record."""
import math
import tracemalloc

import numpy as np
import pytest

from spider import forage2d, world2d


def test_chargers_eaten_counts_different_chargers():
    steps = 4
    tags = np.tile(np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]), (3, steps, 1, 1))
    pos = np.array([[[0.1, 0.0]] * 4,
                    [[0.1, 0.0], [2.0, 0.0], [5.1, 0.0], [5.1, 0.0]],
                    [[0.0, 2.0]] * 4])
    ate = np.zeros((3, steps), bool)
    ate[0, [0, 2]] = True  # the same charger twice: it went dark under the robot and lit again
    ate[1, [0, 2]] = True
    track = {"tags": tags, "pos": pos, "ate": ate}
    assert forage2d.chargers_eaten(track).tolist() == [1, 2, 0]


class WalkThenStop:
    """Walks straight on till it touches something; then it lies down there (asks to sleep), or presses on."""
    copies = 1

    def __init__(self, lie):
        self.lie, self.stopped = lie, None

    def __call__(self, o):
        n = len(o["pos"])
        self.stopped = o["bumped"] if self.stopped is None else self.stopped | o["bumped"]
        lying = self.stopped & self.lie
        return np.stack([np.zeros(n), (~lying).astype(float), np.zeros(n), np.where(lying, 1.0, -1.0)], axis=1)


def test_touching_while_up_and_awake_is_counted_apart():
    # The world audit (experiment 129): lying, its servos released, the robot rubs nothing, so contact_awake counts
    # only the touching up and awake; contact, all of it, asleep too, as the score has charged it.
    counted = {}
    for lie in (True, False):
        stats = {}
        forage2d.run(None, 0, [2000001, 2000002], agent=WalkThenStop(lie), sleep=True, pad=0.15, seconds=120.0,
                     life=600.0, margin=0.06, stats=stats)
        counted[lie] = stats["contact"].ravel(), stats["contact_awake"].ravel()
    contact, awake = counted[True]
    assert (contact > 60).all() and (awake < 2).all()
    contact, awake = counted[False]
    assert (contact > 60).all() and (awake == contact).all()


def test_touch_awake_charges_only_the_touching_up_and_awake():
    # Lying at a wall costs nothing with touch_awake (experiment 129): the fitness gains just the price of the touching
    # while lying or getting up (collision times the drain of walking forward at full speed, a second).
    fitness, stats = {}, {}
    for touch_awake in (False, True):
        stats[touch_awake] = {}
        fitness[touch_awake] = forage2d.run(
            None, 0, [2000001, 2000002], agent=WalkThenStop(True), sleep=True, pad=0.15, seconds=120.0, life=600.0,
            margin=0.06, collision=0.01, reserve=0.5, energy=True, touch_awake=touch_awake,
            stats=stats[touch_awake]).ravel()
    contact, awake = stats[False]["contact"].ravel(), stats[False]["contact_awake"].ravel()
    assert (contact - awake > 60).all()
    assert np.allclose(fitness[True] - fitness[False], 0.01 * forage2d.walking_drain(600.0) * (contact - awake))


def test_contacts_less_than_a_second_apart_are_one_blow():
    # The judge: a blow is the start of a contact at HIT_SPEED or more; contacts less than BLOW_APART apart are one
    # contact and one blow, its first start fast enough (a soft touch then a ram is still a blow); asleep, none.
    steps = round(forage2d.BLOW_APART / forage2d.DT)
    impact = np.full(80, -1.0)
    impact[[0, 1, 2]] = 0.2            # a blow, pressing on
    impact[2 + steps] = 0.3            # back less than a second after: the same contact
    impact[3 + 2 * steps] = 0.01       # a second apart, soft: a new contact, no blow yet
    impact[5 + 2 * steps] = 0.06       # then a ram in the same contact: its blow
    impact[6 + 3 * steps] = 0.5        # a new contact, asleep: none
    impact[7 + 4 * steps] = 0.04       # a new one, too slow
    awake = np.ones(80, bool)
    awake[6 + 3 * steps] = False
    assert forage2d.blow_steps(impact, awake).tolist() == [0, 5 + 2 * steps]
    blows = forage2d.Blows(2)
    online = [blows.step(np.stack([impact[k], impact[k]]), np.stack([awake[k], True])) for k in range(80)]
    assert np.flatnonzero([o[0] for o in online]).tolist() == [0, 5 + 2 * steps]
    assert np.flatnonzero([o[1] for o in online]).tolist() == [0, 5 + 2 * steps, 6 + 3 * steps]


class Ram(WalkThenStop):
    """Walks straight on at speed (of full) till it touches something, then backs off for 2 s and rams again."""

    def __init__(self, speed):
        super().__init__(False)
        self.speed, self.since = speed, None

    def __call__(self, o):
        n = len(o["pos"])
        self.since = np.where(o["bumped"], 0, (self.since if self.since is not None else np.full(n, 99)) + 1)
        back = self.since < 2 / forage2d.world2d.DECIDE
        return np.stack([np.zeros(n), np.where(back, -1.0, self.speed), np.zeros(n), np.full(n, -1.0)], axis=1)


def test_a_blow_costs_one_battery_whatever_its_speed():
    # Rams at 0.3 of full speed (0.07 m/s) and at full speed: each blow costs forage2d.BLOW, a battery.
    fitness, blows = {}, {}
    for speed in (0.3, 1.0):
        for hit in (None, 0.0):
            stats = {}
            fitness[speed, hit] = forage2d.run(
                None, 0, [2000003, 2000004], agent=Ram(speed), sleep=True, pad=0.15, seconds=60.0, life=600.0,
                reserve=0.5, energy=True, touch_awake=True, hit=hit, stats=stats).ravel()
            blows[speed, hit] = stats["blows"].ravel()
        assert (blows[speed, None] >= 2).all()
        assert np.allclose(fitness[speed, 0.0] - fitness[speed, None], forage2d.BLOW * blows[speed, None])


def test_the_journal_follows_the_measure_to_the_end_and_notes_each_blow():
    # A line each JOURNAL s and at each event (the addendum, item 38): its last measure is the life's, its blows the
    # life's, each blow a line, so the ratchet can cut a life at any time.
    journal, stats = [], {}
    fitness = forage2d.run(None, 0, [2000003, 2000004], agent=Ram(1.0), sleep=True, pad=0.15, seconds=60.0,
                           life=600.0, reserve=0.5, energy=True, touch_awake=True, stats=stats, journal=journal)
    for robot in (0, 1):
        mine = [line for line in journal if line[0] == robot]
        assert [line[1] for line in mine if line[2] == "tick"] == pytest.approx(np.arange(10.0, 61.0, 10.0))
        assert sum(line[2] == "blow" for line in mine) == stats["blows"].ravel()[robot] >= 2
        assert mine[-1][7] == stats["blows"].ravel()[robot]
        assert mine[-1][3] == pytest.approx(fitness.ravel()[robot])


def test_the_touching_price_is_twice_walking_forward_in_the_world(monkeypatch):
    # A second touching awake costs TOUCH (2) times the drain of walking forward at full speed, from the world's DRAIN
    # (SPIDER_BATTERY's) and the battery's life: about 0.006 a battery with the default DRAIN and a 600 s life.
    assert forage2d.TOUCH == 2.0
    assert 2 * forage2d.walking_drain(600.0) == pytest.approx(2 * 1.87 / 600)
    monkeypatch.setattr(forage2d, "DRAIN", np.array([0.07, 0.35, 0.20]))
    assert forage2d.walking_drain(300.0) == pytest.approx(1.35 / 300)
    fitness, stats = {}, {}
    for collision in (None, 0.0):
        stats[collision] = {}
        fitness[collision] = forage2d.run(
            None, 0, [2000001, 2000002], agent=WalkThenStop(False), sleep=True, pad=0.15, seconds=60.0, life=300.0,
            reserve=0.5, energy=True, touch_awake=True, collision=collision, hit=0.0, stats=stats[collision]).ravel()
    awake = stats[None]["contact_awake"].ravel()
    assert (awake > 20).all()
    assert np.allclose(fitness[0.0] - fitness[None], 2 * 1.35 / 300 * awake)


def test_a_life_starts_with_its_battery_drawn_from_start_charge():
    # The judge's lives start at 0.15 to 0.3 of the battery (task-and-progress.md); the same draw for a seed.
    seeds = list(range(2000100, 2000116))
    start = {}
    for low, high in ((0.6, 1.0), (0.15, 0.3)):
        stats = {}
        forage2d.run(None, 0, seeds, agent=WalkThenStop(False), sleep=True, pad=0.15, seconds=1.0, life=600.0,
                     reserve=0.5, energy=True, stats=stats, start_charge=(low, high))
        start[low] = stats["start"].ravel()
        assert ((start[low] >= low) & (start[low] <= high)).all()
    assert np.allclose((start[0.15] - 0.15) / 0.15, (start[0.6] - 0.6) / 0.4)


class Knowing(WalkThenStop):
    """WalkThenStop pressing on, keeping what it is told it knows."""

    def __init__(self):
        super().__init__(False)
        self.known = []

    def __call__(self, o):
        self.known.append(np.array(o["known"]))
        return super().__call__(o)


def test_the_tags_a_flat_lacks_are_absent(monkeypatch):
    # With area each flat has its own count of chargers (experiment 129): in a batch the tags of a flat with fewer than
    # the most are absent: never known, holding nothing; each arena goes as it would alone with its count of foods.
    monkeypatch.setenv("SPIDER_FLAT", ",".join(f"worlds/train/{n}.json" for n in range(1, 10)))
    seeds, counts = [2000000, 2000001, 2000006], [7, 4, 6]  # flats 4, 6 and 3

    def episodes(seeds, foods, area, agent):
        stats = {}
        fitness = forage2d.run(None, 0, seeds, agent=agent, sleep=True, pad=0.15, seconds=60.0, life=600.0,
                               margin=0.06, foods=foods, known=1.0, reserve=0.5, energy=True, area=area, stats=stats)
        return np.array([fitness.ravel(), *(stats[k].ravel() for k in ("left", "taken", "darks", "contact"))])

    knowing = Knowing()
    together = episodes(seeds, 4, 12.0, knowing)
    assert all((known == (np.arange(7) < np.array(counts)[:, None])).all() for known in knowing.known)
    for i, (seed, count) in enumerate(zip(seeds, counts)):
        assert np.array_equal(together[:, i], episodes([seed], count, None, WalkThenStop(False))[:, 0]), seed


def test_the_store_as_a_life_ends_leaves_out_the_refill_after_the_robot_s_death():
    # Issue 54: a robot's chargers go on refilling after it dies, so "left" (at the end) holds more than the store as
    # its life ended; for a robot that lives to the end the two are alike.
    def store(life):
        stats = {}
        forage2d.run(None, 0, [2000001], agent=WalkThenStop(False), sleep=True, pad=0.15, seconds=60.0, life=life,
                     margin=0.06, foods=4, reserve=0.5, energy=True, stats=stats)
        return {k: float(np.ravel(stats[k])[0]) for k in ("end", "stocked", "left_life", "left")}

    dies, lives = store(20.0), store(6000.0)
    assert dies["end"] == 0.0 and dies["left_life"] < dies["left"] - 1e-3
    assert lives["end"] > 0.0 and lives["left_life"] == lives["left"]
    assert dies["stocked"] == lives["stocked"] > 0.0


def test_the_camera_turned_reads_a_tag_aside_with_its_bearing_off_the_body():
    # Experiment 193: a tag 60 degrees off the heading, facing the robot 1.5 m away, lies outside the field of the camera
    # looking ahead and inside it with the camera turned PAN_LIMIT; the bearing it gives is off the body's heading.
    from types import SimpleNamespace
    side = np.radians(60.0)
    tags = 1.5 * np.array([[[np.cos(side), np.sin(side)]]])
    discs = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), centres=np.zeros((1, 1, 2)),
                            radii=np.zeros((1, 1)))
    never_missed = SimpleNamespace(random=lambda shape: np.ones(shape))
    ahead, turned = (forage2d.camera(discs, tags, -tags / 1.5, np.zeros((1, 1), bool), never_missed, pan)
                     for pan in (None, np.array([forage2d.PAN_LIMIT])))
    eye = forage2d.CAMERA_X * np.array([np.cos(forage2d.PAN_LIMIT), np.sin(forage2d.PAN_LIMIT)])
    assert not ahead[0][0] and turned[0][0]
    assert np.isclose(turned[1][0], np.arctan2(*(tags[0, 0] - eye)[::-1]))


def test_a_mat_is_seen_from_mat_near_ahead_of_the_eye_along_the_camera_s_axis_as_the_detector(monkeypatch):
    # exp264: the real detector finds no disc nearer than its CLOSEST ahead (the frame holds the legs and claws there),
    # however near it lies to the eye; one 0.65 m off at 25 degrees is 0.59 m ahead.
    from types import SimpleNamespace
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", math.pi)  # a mat's from any side, as SPIDER_MATS sets it
    discs = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), centres=np.zeros((1, 1, 2)),
                            radii=np.zeros((1, 1)))
    never_missed = SimpleNamespace(random=lambda shape: np.ones(shape))
    seen = []
    for bearing, distance in ((0.0, 0.65), (np.radians(25.0), 0.65), (np.radians(25.0), 0.7)):
        tags = forage2d.CAMERA_X * np.array([[[1.0, 0.0]]]) + distance * np.array([[[np.cos(bearing),
                                                                                       np.sin(bearing)]]])
        seen.append(bool(forage2d.camera(discs, tags, np.zeros_like(tags), np.zeros((1, 1), bool), never_missed)[0][0]))
        assert seen[-1] == forage2d.in_mat_sight(bearing, distance)
    assert seen == [True, False, True]


class Panning(WalkThenStop):
    """WalkThenStop pressing on, turning its camera by a fifth column of commands; keeping the turns it is told the
    camera looked by."""

    def __init__(self, turn):
        super().__init__(False)
        self.turn, self.looked = turn, []

    def __call__(self, o):
        self.looked.append(np.array(o["pan"]))
        command = super().__call__(o)
        return np.concatenate([command, np.full((len(command), 1), self.turn)], axis=1)


def test_a_fifth_command_turns_the_camera_for_the_next_look_within_the_arm_s_reach():
    # Experiment 193: the arm's base turns the camera at most PAN_LIMIT either way; the observation says by how much the
    # camera looked, and the record keeps it.
    agent = Panning(-1.0)
    _, track = forage2d.run(None, 0, [2000001], record=True, agent=agent, sleep=True, pad=0.15, seconds=5.0,
                            life=600.0, margin=0.06)
    assert agent.looked[0].tolist() == [0.0] and len(agent.looked) > 2
    assert all(looked.tolist() == [-forage2d.PAN_LIMIT] for looked in agent.looked[1:])
    assert np.isclose(track["pan"][0, -1], -forage2d.PAN_LIMIT)
    _, track = forage2d.run(None, 0, [2000001], record=True, agent=WalkThenStop(False), sleep=True, pad=0.15,
                            seconds=5.0, life=600.0, margin=0.06)
    assert "pan" not in track


def test_a_record_takes_about_its_own_size_in_memory():
    # Each step's arrays kept in lists and stacked at the end held the record twice and more at once: spider.deaths'
    # 64 episodes of 6 hours in a flat took 9.7 GB (2026-12-21).
    seeds = [2000001, 2000002]
    forage2d.run(None, 0, seeds, agent=WalkThenStop(False), seconds=1.0)  # what only the first run makes
    tracemalloc.start()
    try:
        _, track = forage2d.run(None, 0, seeds, record=True, agent=WalkThenStop(False), seconds=100.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    size = sum(v.nbytes for v in track.values())
    assert peak < 1.3 * size, (peak, size)


def test_wall_ranges_in_one_kernel_match_the_rays_one_by_one():
    # The camera's rays were once a numba sonar call each, with numpy's noise between: the kernel doing all of them
    # must give the same bits and draw the same random numbers.
    from types import SimpleNamespace

    from spider import fast2d
    n, m = 64, 400
    rng = np.random.default_rng(5)
    radii = rng.uniform(0.02, 0.3, (n, m)) * (rng.random((n, m)) < 0.9)
    discs = SimpleNamespace(pos=rng.uniform(-4.5, 4.5, (n, 2)), heading=rng.uniform(-np.pi, np.pi, n),
                            half=np.full(n, 5.0), centres=rng.uniform(-5, 5, (n, m, 2)), radii=radii)

    def ray_by_ray(rng, near, measured):
        out = np.empty((n, forage2d.WALL_RAYS))
        for k, a in enumerate(np.linspace(-forage2d.FIELD, forage2d.FIELD, forage2d.WALL_RAYS)):
            best = fast2d.sonar(discs.pos, discs.heading + a, discs.half, discs.centres, discs.radii, np.zeros(n),
                                *fast2d.grid(discs.half, discs.centres, discs.radii, None))
            if measured is None:
                out[:, k] = np.where(best < forage2d.WALL_REACH,
                                     best * (1 + forage2d.WALL_NOISE * rng.normal(size=n)), forage2d.WALL_REACH)
            else:
                hit = discs.pos + np.minimum(best, forage2d.WALL_REACH)[:, None] * np.stack(
                    [np.cos(discs.heading + a), np.sin(discs.heading + a)], 1)
                out[:, k] = measured.read(best, hit, rng)
        out = np.clip(out, 0.02, forage2d.WALL_REACH)
        return np.maximum(out, forage2d.WALL_NEAR) if near else out

    for measured in (None, forage2d.CameraErrors(list(range(8)), discs.half)):
        for near in (False, True):
            fused, single = np.random.default_rng(1), np.random.default_rng(1)
            got = forage2d.wall_ranges(discs, fused, near, measured)
            assert np.array_equal(got, ray_by_ray(single, near, measured))
            assert fused.random() == single.random()
            assert (got < forage2d.WALL_REACH).mean() > 0.3


def test_the_posts_grid_gives_the_same_bits_as_every_post():
    # The kernels look only at the posts in the grid's cells a disc or a ray passes over: they must give what looking
    # at every post (a grid of one cell) gives, to the bit, with robots on a post's edge (or the margin's) to the
    # rounding, posts of no radius and posts beyond the walls.
    from types import SimpleNamespace

    from spider import fast2d, world2d
    n, m, f = 96, 300, 12
    rng = np.random.default_rng(7)
    half = np.repeat(rng.uniform(2.5, 5.0, n // 2), 2)
    centres = np.repeat(rng.uniform(-1, 1, (n // 2, m, 2)), 2, axis=0) * (half[:, None, None] + 0.5)
    radii = np.repeat(rng.uniform(0.02, 0.3, (n // 2, m)) * (rng.random((n // 2, m)) < 0.9), 2, axis=0)
    pos = rng.uniform(-1, 1, (n, 2)) * (half[:, None] - world2d.RADIUS)
    for i in range(0, n, 3):
        k = int(np.argmax(radii[i]))
        a = rng.uniform(-np.pi, np.pi)
        gap = world2d.RADIUS + radii[i, k] + (0.05 if i % 2 else 0.0) + rng.choice([-1e-12, 0.0, 1e-12, 1e-7])
        pos[i] = centres[i, k] + gap * np.array([np.cos(a), np.sin(a)])
    heading = rng.uniform(-np.pi, np.pi, n)
    fine, whole = fast2d.grid(half, centres, radii), fast2d.grid(half, centres, radii, None)
    assert fine[5] > 10 and whole[5] == 1 and fine[2].max() == n // 2 - 1

    commands = rng.uniform(-1, 1, (30, n, 3))
    commands[0] = 0.0  # the first step leaves every robot where it is, on the edges
    for margin in (0.0, 0.05):
        runs = []
        for g in (fine, whole):
            velocity, head, at, impact, steps = np.zeros((n, 3)), heading.copy(), pos.copy(), np.zeros(n), []
            for command in commands:
                touched = fast2d.move(command, velocity, head, at, np.ones((n, 3)), np.zeros((n, 3)), np.full(n, 0.3),
                                      np.zeros((n, 2)), half, centres, radii, margin, impact, *g)
                steps.append(np.concatenate([touched, at.ravel(), impact, head, velocity.ravel()]))
            runs.append(np.array(steps))
        assert np.array_equal(*runs)
        assert 0 < runs[0][0, :n].sum() < n

    spread = rng.uniform(0, 0.3, n)
    assert np.array_equal(*(fast2d.sonar(pos, heading, half, centres, radii, spread, *g) for g in (fine, whole)))

    def discs(g, radii=radii):
        return SimpleNamespace(pos=pos, heading=heading, half=half, centres=centres, radii=radii, grid=g)

    for measured in (None, forage2d.CameraErrors(list(range(8)), half)):
        assert np.array_equal(*(forage2d.wall_ranges(discs(g), np.random.default_rng(1), True, measured)
                                for g in (fine, whole)))
    bearing = heading[:, None] + rng.uniform(-0.6, 0.6, (n, f))
    tags = pos[:, None] + rng.uniform(0.1, 2.2, (n, f, 1)) * np.stack([np.cos(bearing), np.sin(bearing)], -1)
    turn = bearing + np.pi + rng.uniform(-1.2, 1.2, (n, f))
    normals = np.stack([np.cos(turn), np.sin(turn)], -1)
    seen = [forage2d.camera(discs(g, r), tags, normals, np.zeros((n, f)), np.random.default_rng(2))
            for g, r in ((fine, radii), (whole, radii), (None, np.zeros_like(radii)))]
    assert all(np.array_equal(a, b) for a, b in zip(seen[0], seen[1]))
    assert (seen[0][3] != seen[2][3]).sum() > 10  # posts hid some tags
    lasts = []
    for g in (fine, whole):
        sight = forage2d.Sight(discs(g))
        sight.look(discs(g), 5.0, np.ones(n, bool))
        lasts.append(np.concatenate([sight.last.ravel(), sight.fresh, sight.time]))
    assert np.array_equal(*lasts)


class TurnAndWalk:
    """Turns left and walks on (an arc), keeping what it is told of its pose each decision."""
    copies = 1

    def __init__(self):
        self.told, self.faced = [], []

    def __call__(self, o):
        n = len(o["pos"])
        self.told.append((o["pos"].copy(), np.array(o["heading"], float)))
        facing = np.arctan2(o["normal"][:, 1], o["normal"][:, 0]) - o["heading"]
        self.faced.append(np.where(o["seen"], (facing + np.pi) % (2 * np.pi) - np.pi, np.nan))
        return np.stack([np.full(n, 0.3), np.full(n, 0.5), np.zeros(n), np.full(n, -1.0)], axis=1)


def test_the_dead_reckoned_pose_drifts_by_the_gyros_bias(monkeypatch):
    # Experiment 216: with SPIDER_ODOMETRY the brain is told its pose by dead reckoning. With no error it is the true
    # pose; with the gyro's bias alone the heading drifts by the bias a second, the position from the first step on. The
    # tag's normal the camera sees is told in the same frame: its turn off the told heading stays the true one.
    told, faced = {}, {}
    for odometry in (None, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        monkeypatch.setattr(forage2d, "ODOMETRY", odometry)
        agent = TurnAndWalk()
        forage2d.run(None, 0, [2000001, 2000002], agent=agent, sleep=True, pad=0.15, seconds=30.0, life=600.0)
        told[odometry], faced[odometry] = agent.told, np.array(agent.faced)
    for (p, h), (q, g) in zip(told[None], told[(0.0, 0.0, 0.0)]):
        assert np.allclose(p, q, atol=1e-9) and np.allclose(h, g, atol=1e-9)
    (p, h), (q, g) = told[None][-1], told[(0.0, 1.0, 0.0)][-1]
    bias = np.degrees(g - h) / 30.0
    seeds = np.array([np.random.default_rng([s, 79]).normal(size=4)[1] for s in (2000001, 2000002)])
    assert np.allclose(bias, seeds, atol=0.05)
    assert (np.linalg.norm(p - q, axis=1) > 0.01).all()
    assert np.isfinite(faced[None]).sum() > 3
    assert np.allclose(faced[None], faced[(0.0, 1.0, 0.0)], atol=1e-9, equal_nan=True)


def test_the_gyros_bias_by_kind_of_walking(monkeypatch):
    # Experiment 223: a fourth SPIDER_ODOMETRY field adds the gyro's bias while walking, one for each kind of walking (the
    # Gyro session: turning left and right drifted differently). TurnAndWalk walks (its forward part is larger), so the
    # heading drifts by the arena's walking bias; the rest draws as without it.
    assert list(forage2d.gait_kind(np.array([[0.5, 0.2, 0.0], [-0.5, 0.0, 0.3], [0.3, 0.5, 0.0], [0.0, 0.0, -0.2],
                                             [0.0, 0.0, 0.0]]))) == [0, 1, 2, 2, -1]
    told = {}
    for odometry in ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)):
        monkeypatch.setattr(forage2d, "ODOMETRY", odometry)
        agent = TurnAndWalk()
        forage2d.run(None, 0, [2000001, 2000002], agent=agent, sleep=True, pad=0.15, seconds=30.0, life=600.0)
        told[odometry] = agent.told
    (p, h), (q, g) = told[(0.0, 0.0, 0.0)][-1], told[(0.0, 0.0, 0.0, 1.0)][-1]
    bias = np.degrees(g - h) / 30.0
    seeds = np.array([np.random.default_rng([s, 89]).normal(size=3)[2] for s in (2000001, 2000002)])
    assert np.allclose(bias, seeds, atol=0.05)


def test_the_gyros_turn_scale(monkeypatch):
    # Experiment 227: SPIDER_GYRO_SCALE reads every turn off by the arena's scale (the Overhead session: both ways short
    # by about 0.8 %). TurnAndWalk turns all the time: the told heading's turn is the true one times the scale.
    told = {}
    monkeypatch.setattr(forage2d, "ODOMETRY", (0.0, 0.0, 0.0))
    for scale in (None, (0.1, 0.05)):
        monkeypatch.setattr(forage2d, "GYRO_SCALE", scale)
        agent = TurnAndWalk()
        forage2d.run(None, 0, [2000001, 2000002], agent=agent, sleep=True, pad=0.15, seconds=30.0, life=600.0)
        told[scale] = np.array([h for _, h in agent.told])
    true = np.unwrap(told[None], axis=0)
    turn = np.unwrap(told[(0.1, 0.05)], axis=0)
    z = np.array([np.random.default_rng([s, 97]).normal() for s in (2000001, 2000002)])
    assert np.allclose((turn[-1] - turn[0]) / (true[-1] - true[0]), 1.0 + 0.1 + 0.05 * z, atol=1e-6)


class Ahead:
    copies = 1

    def __init__(self):
        self.told = []

    def __call__(self, o):
        n = len(o["pos"])
        self.told.append(o["pos"].copy())
        return np.stack([np.zeros(n), np.ones(n), np.zeros(n), np.full(n, -1.0)], axis=1)


def test_a_stall_slides_the_dead_reckoned_pose_till_it_is_found(monkeypatch):
    # Experiment 256: pushing on a wall, the real robot dead-reckons its gait's steps till its stall detector finds the
    # stall (SPIDER_STALL s). Walking ahead for 60 s it meets a wall: found at once (0) the told pose is the unset one;
    # never found (inf) it walks on through the wall; found after 2 s it slides less than never found, and taking the
    # 2 s back (REWIND) leaves it about where found at once would.
    monkeypatch.setattr(forage2d, "ODOMETRY", (0.0, 0.0, 0.0))
    told = {}
    for stall in (None, (0.0,), (2.0,), (2.0, 1.0), (2.0, 2.0), (2.0, 2.0, 0.3), (np.inf,)):
        monkeypatch.setattr(forage2d, "STALL", stall)
        agent = Ahead()
        forage2d.run(None, 0, [2000001, 2000002], agent=agent, sleep=True, pad=0.15, seconds=60.0, life=600.0,
                     record="light")
        told[stall] = np.array(agent.told)
    assert np.allclose(told[None], told[(0.0,)], atol=1e-9)
    off = {k: np.linalg.norm(v[-1] - told[None][-1], axis=1) for k, v in told.items()}
    assert (off[(np.inf,)] > 2.0).all()
    assert (off[(2.0,)] > 0.05).all() and (off[(2.0,)] < off[(np.inf,)]).all()
    assert (off[(2.0, 1.0)] < 0.2 * off[(2.0,)]).all()
    # Taking back all it walked (REWIND 2, as the robot can) takes back a true slide along the wall too.
    assert (off[(2.0, 2.0)] > off[(2.0, 1.0)] + 0.01).any() and (off[(2.0, 2.0)] < off[(2.0,)]).all()
    # A contact counted as a stall only while the body nearly stops (SLOW) keeps the slide along the wall.
    assert (off[(2.0, 2.0, 0.3)] < 0.05).all()


def test_the_battery_s_costs_come_from_spider_battery():
    import os
    import subprocess
    import sys
    code = "from spider import forage2d as f; print(f.DRAIN.tolist(), f.LYING_DRAIN, float(f.drain([[0, 1, 0]])[0]))"
    env = dict(os.environ, SPIDER_BATTERY="0.07,0.35,0.2,0.11")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["[0.07,", "0.35,", "0.2]", "0.11", "1.35"]


def test_a_door_is_in_the_sonar_while_shut_and_never_shuts_on_the_robot(monkeypatch):
    # SPIDER_DOORS: a door's posts stand in the world while it is shut and are gone while it is open (the posts' grid
    # kept, holding them shut); its shutting waits while the robot is in the doorway.
    from spider import world2d
    monkeypatch.setattr(forage2d, "DOORS", (5.0, 0.5))
    centres = np.array([[[1.0, y] for y in np.linspace(-1.0, 1.0, 21)]])
    discs = world2d.Discs([1], 1, arena=(np.array([3.0]), centres, np.full((1, 21), 0.05)))
    discs.heading = np.zeros(1)
    doors = forage2d.Doors([1], 1, np.zeros((1, 21), int), discs)

    def ahead():
        return world2d.fast2d.sonar(discs.pos, discs.heading, discs.half, discs.centres, discs.radii, np.zeros(1),
                                    *discs.grid)[0]

    readings = {}
    for step in range(600):
        doors.step(discs, step * world2d.DT)
        readings.setdefault(bool(doors.shut[0, 0]), set()).add(round(ahead(), 6))
    assert readings == {True: {round(0.95 - world2d.SONAR_X, 6)}, False: {round(3.0 - world2d.SONAR_X, 6)}}
    assert 6 < doors.switches[0] < 20  # every 5 s on average over 60 s
    while doors.shut[0, 0]:
        step += 1
        doors.step(discs, step * world2d.DT)
    discs.pos[:] = [1.0 - world2d.RADIUS, 0.3]
    doors.next[0, 0] = step * world2d.DT
    for step in range(step, step + 100):
        doors.step(discs, step * world2d.DT)
    assert not doors.shut[0, 0] and (discs.radii == 0).all()
    discs.pos[:] = [0.0, 0.0]
    doors.step(discs, step * world2d.DT)
    assert doors.shut[0, 0] and (discs.radii == 0.05).all()


def test_a_sector_of_rays_sees_a_chair_s_leg_between_the_middle_lines():
    # exp263: the real robot walked into chair legs that fell between its camera's rays (exp262).
    from types import SimpleNamespace

    from spider import world2d
    between = (forage2d.WALL_ANGLES[3] + forage2d.WALL_ANGLES[4]) / 2
    leg = 0.6 * np.array([np.cos(between), np.sin(between)])
    discs = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), half=np.full(1, 5.0),
                            centres=leg[None, None], radii=np.full((1, 1), 0.015))
    for fast in (world2d.fast2d, None):
        world2d.fast2d, saved = fast, world2d.fast2d
        try:
            thin = forage2d.wall_ranges(discs, np.random.default_rng(0), sector=1)[0]
            wide = forage2d.wall_ranges(discs, np.random.default_rng(0), sector=9)[0]
        finally:
            world2d.fast2d = saved
        assert (thin == forage2d.WALL_REACH).all()
        assert wide[3] < 0.7 and wide[4] < 0.7, wide
        assert (np.delete(wide, [3, 4]) == forage2d.WALL_REACH).all()


def test_the_belly_within_15_cm_of_a_mat_s_centre_is_on_it_and_16_cm_is_not():
    docks = np.array([[[1.0, 1.0], [3.0, 1.0]]] * 3)
    pos = np.array([[1.14, 1.0], [1.0, 1.16], [3.0, 1.1]])
    out = np.array([[False, False], [False, False], [False, True]])
    d, within = forage2d.on_mat(pos, docks, out, 0.15)
    assert within.tolist() == [True, False, False]
    assert np.isinf(d[2, 1])


def test_a_pad_other_than_spider_mat_s_is_refused(monkeypatch):
    monkeypatch.setattr(forage2d, "MAT", (0.15, 1.0, 0.0, 0.45))
    with pytest.raises(ValueError, match="two mat tolerances"):
        forage2d.run(None, 0, [2000001], agent=WalkThenStop(True), sleep=True, pad=0.2, seconds=1.0, life=600.0)



def test_net_charge_fills_an_empty_battery_in_charge_s_while_lying_drains_it(monkeypatch):
    monkeypatch.setattr(forage2d, "LYING_DRAIN", 0.11)
    gross = forage2d.gross_charge(10800.0, 840.0)
    assert 10800.0 * (1.0 / gross - 0.11 / 840.0) == pytest.approx(1.0)


class Toppling(world2d.Discs):
    """The flat world's disc that falls, as a body on six legs may, after FALL s."""
    FALL = 5.0

    def __init__(self, *args):
        super().__init__(*args)
        self.clock = 0.0

    def move(self, command):
        self.clock += forage2d.DT
        return super().move(command)

    @property
    def fallen(self):
        return np.full(len(self.pos), self.clock >= self.FALL - 1e-9)


def test_a_fall_ends_the_life_with_the_battery_as_it_is_and_no_price():
    # A fall ends the life (task-and-progress.md): the battery left counts as it is; a flat battery and a life lived
    # to its end are told apart by end_cause.
    seeds = [2000001, 2000002]
    runs = {}
    for name, body, life in (("fall", Toppling, 600.0), ("flat", None, 2.0), ("end", None, 600.0)):
        stats = {}
        fitness = forage2d.run(None, 0, seeds, agent=WalkThenStop(False), sleep=True, pad=0.15, seconds=20.0,
                               life=life, reserve=0.5, energy=True, stats=stats, body=body)
        runs[name] = fitness.ravel(), stats
    fitness, stats = runs["fall"]
    assert stats["end_cause"].ravel().tolist() == [2, 2]
    assert np.allclose(stats["lived"], Toppling.FALL)
    assert np.allclose(fitness, stats["end"].ravel() - stats["start"].ravel()
                       - forage2d.TOUCH * forage2d.walking_drain(600.0) * stats["contact"].ravel()
                       - stats["blows"].ravel())
    assert (stats["end"] > 0).all()
    assert runs["flat"][1]["end_cause"].ravel().tolist() == [1, 1]
    assert runs["end"][1]["end_cause"].ravel().tolist() == [0, 0]
    assert np.allclose(runs["end"][1]["lived"], 20.0)


def test_lying_down_and_getting_up_drain_standing_s_share_for_their_scripted_time(monkeypatch):
    # SPIDER_LYING (the judge's): lying down 1.7 s and getting up 1.5 s, at standing's drain, not lying's.
    spent = {}
    for script in (None, 0.63):
        monkeypatch.setattr(forage2d, "TRANSITION_DRAIN", script)
        stats = {}
        forage2d.run(None, 0, [2000001], agent=WalkThenStop(True), sleep=True, pad=0.15, seconds=60.0, life=600.0,
                     reserve=0.5, energy=True, stats=stats, delay=1.7, wake=1.5)
        spent[script] = float(stats["spent"].ravel()[0])
        assert stats["sleeps"].ravel()[0] == 1
    assert spent[0.63] - spent[None] == pytest.approx(1.7 * (0.63 - forage2d.LYING_DRAIN) / 600.0, rel=1e-6)


def _ledger(events, seconds=4.0, dt=0.001):
    # events: (start, end, part, obstacle, speed): the pair touches from start to end at speed (its start's).
    ledger, total = forage2d.Contacts(), np.zeros(3)
    for k in range(round(seconds / dt)):
        t = k * dt
        touching = {(p, o): v for s, e, p, o, v in events if s - 1e-9 <= t < e - 1e-9}
        total += ledger.step(touching, t, dt)
    return total


def test_contacts_price_starts_and_count_blows_per_obstacle():
    hard = forage2d.HIT_SPEED
    # Two obstacles struck at once: two blows, two batteries.
    assert _ledger([(0, 0.1, "foot", 1, hard), (0, 0.1, "body", 2, hard)])[:2] == pytest.approx([2, 2])
    # Blows on one obstacle 0.999 s apart are one, 1.001 s apart two; the second's price what it adds over the first's
    # fading memory.
    paid, blows, _ = _ledger([(0, 0.1, "foot", 1, hard), (0.999, 1.1, "body", 1, hard)])
    assert blows == 1 and paid == pytest.approx(1 + 0.999)
    assert _ledger([(0, 0.1, "foot", 1, hard), (1.001, 1.1, "body", 1, hard)])[:2] == pytest.approx([2, 2])
    # A blow, 3 s rubbing, a blow: two; the rubbing seconds are touching.
    paid, blows, touching = _ledger([(0, 3.5, "foot", 1, hard), (3.0, 3.1, "body", 1, hard)])
    assert (paid, blows) == pytest.approx((2, 2)) and touching == pytest.approx(3.5)
    # A weak touch does not extend the window: blow, touch 0.6 s later, blow 1.2 s after the first = two blows.
    paid, blows, _ = _ledger([(0, 0.1, "a", 1, hard), (0.6, 0.7, "b", 1, hard / 2), (1.2, 1.3, "c", 1, hard)])
    assert blows == 2 and paid == pytest.approx(1 + (0.5 - 0.4) + (1 - 0.5 * 0.4))
    # A foot pressed on the wall, the body striking it 2 s later: full price.
    paid, blows, _ = _ledger([(0, 3, "foot", 1, 0.0), (2, 2.1, "body", 1, hard)])
    assert (paid, blows) == pytest.approx((1, 1))
    # A slow touch costs its share: 0.025 m/s half a battery, no blow.
    assert _ledger([(0, 0.1, "foot", 1, hard / 2)])[:2] == pytest.approx([0.5, 0])


def test_contacts_count_blows_by_obstacle():
    hard, ledger = forage2d.HIT_SPEED, forage2d.Contacts()
    for t, touching in [(0.0, {("foot", "chair"): hard}), (0.5, {}), (0.6, {("body", "chair"): hard}),
                        (1.2, {("foot", "chair"): hard, ("body", "wall"): hard / 2})]:
        ledger.step(touching, t, 0.1)
    assert ledger.struck == {"chair": 2}


def turn_of(v, h):
    return (math.atan2(v[1], v[0]) - h + math.pi) % (2 * math.pi) - math.pi


class LieThenLook:
    """Walks to the nearest mat (by the truth), lies on it till the mat is emptied and 5 s more, then backs off 12 s,
    turns to it and looks at it: what it was told lying on the emptied mat (contact) and then (seen)."""
    copies = 1

    def __init__(self):
        self.t_dark, self.k, self.contact, self.seen = None, None, [], []

    def __call__(self, o):
        truth, t = o["truth"], o["time"]
        dock = truth["dock"][0]
        k = np.linalg.norm(dock - truth["pos"][0], axis=1).argmin() if self.k is None else self.k
        v = dock[k] - truth["pos"][0]
        h = truth["heading"][0]
        if self.t_dark is None and np.isinf(truth["gone"][0]).any():
            self.t_dark, self.k = t, k
        if self.t_dark is None or t < self.t_dark + 5.0:
            if self.t_dark is not None:
                self.contact.append(o["charging"][0])
            if np.linalg.norm(v) < 0.03 or o["asleep"][0]:
                return np.array([[0.0, 0.0, 0.0, 1.0]])
            turn = turn_of(v, h)
            return np.array([[np.clip(3 * turn, -1, 1), float(abs(turn) < 0.3) * min(1.0, 3 * np.linalg.norm(v)),
                              0.0, -1.0]])
        if t < self.t_dark + 20.0:
            return np.array([[0.0, -1.0, 0.0, -1.0]])
        turn = turn_of(v, h)
        if abs(turn) < 0.2:
            self.seen.append(bool(o["seen"][0]) and o["which"][0] == k)
        return np.array([[np.clip(3 * turn, -1, 1), 0.0, 0.0, -1.0]])


def test_an_emptied_mat_stays_in_sight_and_the_contact_signal_is_the_belly_on_it(monkeypatch):
    # SPIDER_STOCK_UNSEEN (the judge's; task-and-progress.md: mats never vanish, whether one is full is not seen):
    # lying on a mat it has emptied, the robot is told its belly is on a mat, and standing back it sees the mat; without
    # it the emptied mat vanishes from the camera and the contact with it.
    monkeypatch.setenv("SPIDER_FLAT", "worlds/flat.json")
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", math.pi)
    told = {}
    for unseen in (False, True):
        monkeypatch.setattr(forage2d, "STOCK_UNSEEN", unseen)
        agent = LieThenLook()
        forage2d.run(None, 0, [2000001], agent=agent, sleep=True, pad=0.15, seconds=200.0, life=600.0, foods=2,
                     dock_out=0.0, reserve=0.01, refill=(5000.0, 5000.0), energy=True, start_charge=(0.2, 0.2))
        assert agent.t_dark is not None and agent.seen
        told[unseen] = np.mean(agent.contact), np.mean(agent.seen)
    assert told[True][0] == 1.0 and told[True][1] > 0.8  # the camera misses a tenth (MISS)
    assert told[False][0] < 0.5 and told[False][1] == 0.0


class Told:
    """Stands turning slowly, keeping what it is told."""
    copies = 1

    def __init__(self):
        self.told = []

    def __call__(self, o):
        self.told.append(o)
        return np.array([[0.3, 0.0, 0.0]])


def test_the_judged_brain_is_told_only_its_sensors(monkeypatch):
    # SPIDER_SENSORS_ONLY (the judge's; task-and-progress.md): no truth, score or mats known from the start; a mat's
    # normal is its told bearing's line (one noisy measurement), none when none is seen; SPIDER_VOLTAGE_NOISE: the
    # battery read off by a normal error.
    monkeypatch.setenv("SPIDER_FLAT", "worlds/flat.json")
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", math.pi)
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4.0, 0.08))
    monkeypatch.setattr(forage2d, "SENSORS_ONLY", True)
    monkeypatch.setattr(forage2d, "VOLTAGE_NOISE", 0.0106)
    agent = Told()
    forage2d.run(None, 0, [2000001], agent=agent, seconds=120.0, life=2388.0, foods=2, start_charge=(0.5, 0.5))
    assert not any("truth" in o or "score" in o or "known" in o for o in agent.told)
    seen = [o for o in agent.told if o["which"][0] >= 0]
    unseen = [o for o in agent.told if o["which"][0] < 0]
    assert seen and unseen
    assert all(np.all(o["normal"][0] == 0.0) for o in unseen)
    for o in seen:
        angle = o["heading"][0] + o["bearing"][0]
        assert np.allclose(o["normal"][0], [-math.cos(angle), -math.sin(angle)])
    readings = np.array([o["battery"][0] for o in agent.told])
    assert 0.007 < np.diff(readings).std() / math.sqrt(2) < 0.015
    with pytest.raises(ValueError, match="oracle"):
        forage2d.run(None, 0, [2000001], agent=Told(), seconds=10.0, foods=2, known=1.0)
