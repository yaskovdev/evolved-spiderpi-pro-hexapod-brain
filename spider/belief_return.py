"""Exp303: one real-teacher return in closed loop. Only the world and the scorer know the room."""
import math

import numpy as np

from spider import belief_step, forage2d, landing, world2d

FIRST, COUNT, BATCH = 303000, 512, 64
LIMIT = 60
LIFE, CHARGE, PAD = 600., 120., .04
LAYOUTS = ("clear", "post", "wall")
ERRORS = ("measured", "persistent", "redrawn")
ARMS = ("stock", "slow", "passive", "wait", "look")


class Room:
    def __init__(self, seeds, layout, errors):
        if layout not in LAYOUTS or errors not in (*ERRORS, "silent"):
            raise ValueError((layout, errors))
        n = len(seeds)
        u, v, w, z = np.array([np.random.default_rng([s, 303]).random(4) for s in seeds]).T
        far = np.asarray(seeds) % 2 == 1
        d = np.where(far, 1.25 + .60 * u, .85 + .17 * u)
        self.disc = np.column_stack((d, np.zeros(n)))
        self.half = d + .50
        self.initial = np.radians(50 * v - 25)
        sign = np.where(w < .5, -1., 1.)
        count = 12 if layout == "wall" else 1
        self.centres = np.zeros((n, count + 1, 2))
        self.centres[:, :-1, 0] = d[:, None] * .5
        self.centres[:, :-1, 1] = sign[:, None] * (.12 + .22 * z[:, None] + .09 * np.arange(count))
        # The final slot is for a camera error. The disc never obstructs a leg, an echo or a mat ray.
        self.centres[:, -1] = self.disc
        self.radii = np.zeros((n, count + 1))
        self.radii[:, :-1] = {"clear": 0., "post": .025, "wall": .05}[layout]
        self.setup(seeds, layout, errors)

    def setup(self, seeds, layout, errors):
        """Attach the same sensors and error streams to a given room geometry."""
        n = len(seeds)
        self.body = world2d.Discs(seeds, 1, robust=True, real=True, arena=(self.half, self.centres, self.radii))
        self.body.heading = self.initial.copy()
        self.body.gains[:, 1:] *= 1.25  # parquet, exp262
        self.body.most = self.radii.copy()
        self.body.most[:, -1] = landing.DISC
        self.camera = forage2d.CameraErrors(seeds, self.half)
        self.mat_camera = forage2d.camera
        self.mat_report = forage2d.told_sight
        self.rng = np.random.default_rng([seeds[0], n, 303])
        faults = np.random.default_rng([seeds[0], n, 303, 1]).random((LIMIT, n, 2)) < .5
        self.silent = errors == "silent"
        if errors in ("persistent", "silent"):
            faults[:] = faults[0]
        elif errors == "measured":
            faults[:] = False
        self.hidden, self.ghost = faults[:, :, 0] & (layout != "clear"), faults[:, :, 1]
        self.missed_posts = None

    def observe(self, t):
        body = self.body
        if self.silent:
            # Suppress interior echoes only. Keep the same walls, clock noise, occlusions and contacts.
            echo = world2d.sonar(body.pos, body.heading, body.half, body.centres, np.zeros_like(body.radii),
                                 body.rng, body.sensor, body.grid)
        else:
            echo = body.sense()
        return echo, *self.sight(t)

    def sight(self, t):
        body = self.body
        view = self.mat_camera(body, self.disc[:, None], np.zeros_like(self.disc[:, None]),
                               np.zeros((len(self.disc), 1), bool), self.rng)
        seen, angle, distance, _ = self.mat_report(view, self.rng)
        # live_brain.Pose.saw_mats also gates the measured vector, not just the physical view.
        seen &= np.array([forage2d.in_mat_sight(b, d) for b, d in zip(angle, distance)])
        return self.sector_view(t), seen, np.where(seen, angle, 0.), np.where(seen, distance, 0.)

    def sector_view(self, t):
        body = self.body
        visible = self.radii.copy()
        visible[self.hidden[t], :-1] = 0.
        if self.missed_posts is not None:
            visible[:, :-1] = np.where(self.missed_posts, 0., visible[:, :-1])
        visible[self.ghost[t], -1] = landing.DISC
        body.swap(visible)
        try:
            return forage2d.wall_ranges(body, self.rng, True, self.camera, sector=9)
        finally:
            body.swap(self.radii)


class Odometry:
    """Batched live_brain.Pose.walked for one decision, never given the body's translation."""

    def __init__(self, n, speeds):
        self.pos = np.zeros((n, 2))
        self.yaw = np.zeros(n)
        self.velocity = np.zeros_like(self.pos)
        self.forward, self.back, self.side = speeds

    def walk(self, command, yaw):
        steps = round(world2d.DECIDE / world2d.DT)
        f = command[:, 1]
        target = np.column_stack((f * np.where(f > 0., self.forward, self.back), command[:, 2] * self.side))
        for k in range(steps):
            self.velocity += (target - self.velocity) * (world2d.DT / world2d.LAG)
            h = self.yaw + (yaw - self.yaw) * ((k + .5) / steps)
            self.pos += world2d.DT * forage2d.turned(self.velocity, h)
        self.yaw = yaw


def observation(t, pose, battery, asleep, senses):
    echo, walls, seen, bearing, distance = senses
    n = len(echo)
    zeros = np.zeros(n)
    empty = np.zeros(n, bool)
    seen = seen & ~asleep
    angle = pose.yaw + bearing
    normal = -np.column_stack((np.cos(angle), np.sin(angle))) * seen[:, None]
    return dict(time=t + 1., vanishes=False, dock_out=0., pos=pose.pos.copy(), heading=pose.yaw.copy(),
                reading=echo, walls=walls, walls_near=True, seen=seen, which=np.where(seen, 0, -1),
                bearing=bearing, distance=distance, normal=normal, mat_seen=empty, mat_which=np.full(n, -1),
                mat_bearing=zeros, mat_distance=zeros, battery=battery.copy(), temperature=np.full(n, 25.7),
                overheated=empty, alive=~asleep, asleep=asleep.astype(float), charging=zeros, docked=empty,
                frame_age=zeros, frame_fresh=~asleep, sonar_fresh=~asleep, stalled=empty)


def sent(teacher, o, previous, command):
    """Repeat the last part of fast_reflex.step for a changed command, or it learns a fictitious obstruction."""
    from spider import fast_reflex

    changed = np.any(teacher.command[:, :3] != command, axis=1) & o["alive"]
    for i in np.flatnonzero(changed):
        features = np.empty(8)
        features[:3], features[3:6] = command[i], previous[i]
        features[6:] = fast_reflex.heat_level(o["temperature"][i]), o["overheated"][i]
        move = fast_reflex.model_move(features, *teacher.model)
        teacher.expected[i] = move * teacher.gain_sums[i, 0] / teacher.gain_sums[i, 1]
    teacher.command[:, :3] = teacher.previous[:] = command
    return changed


def run(make, speeds, seeds, layout, errors, arm, *, rest=None, policy=None):
    """One batch. Keep drawing for stopped robots so two divergent histories share the same clock noise."""
    n = len(seeds)
    room = Room(seeds, layout, errors)
    body = room.body
    pose = Odometry(n, speeds)
    bias = np.radians(.02 * np.array([np.random.default_rng([s, 79]).normal(size=2)[1] for s in seeds]))
    teacher = make(n)
    if policy is None:
        policy = belief_step.Policy(n, arm)
    asleep, touching = np.zeros(n, bool), np.zeros(n, bool)
    battery = np.full(n, .60)
    track = []
    for t in range(LIMIT):
        senses = room.observe(t)
        o = observation(t, pose, battery, asleep, senses)
        previous = teacher.previous.copy()
        proposed = teacher(o)
        command, why = policy.decide(o, teacher, previous, proposed)
        asleep = asleep | (proposed[:, 3] > 0.)
        if rest is not None:
            asleep |= rest(teacher.memory, previous, command, ~asleep)
        command[asleep] = 0.
        changed = sent(teacher, o, previous, command)
        cost = np.where(asleep, forage2d.LYING_DRAIN, forage2d.drain(command)) / LIFE
        battery -= cost
        target, pending = belief_step.relative_marks(teacher.memory)
        touch, blows, impacts = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
        track.append(dict(pos=body.pos.copy(), yaw=body.heading.copy(), seen=o["seen"], echo=o["reading"],
                          walls=o["walls"], target=target, pending=pending, command=command, proposed=proposed[:, :3],
                          reason=why, changed=changed, asleep=asleep, cost=cost, touch=touch,
                          blows=blows, impacts=impacts))
        for _ in range(round(world2d.DECIDE / world2d.DT)):
            pos, yaw = body.pos[asleep], body.heading[asleep]
            hit = body.move(command) & ~asleep
            body.pos[asleep], body.heading[asleep], body.velocity[asleep] = pos, yaw, 0.
            touch += hit
            blows += hit & ~touching & (body.impact >= forage2d.HIT_SPEED)
            impacts += np.where(hit & ~touching, (body.impact / world2d.FORWARD)**2, 0.)
            touching = hit
        pose.walk(command, body.heading - room.initial + (t + 1) * bias)
    traces = {k: np.stack([s[k] for s in track]) for k in track[0]}
    traces.update(disc=room.disc, centres=room.centres, radii=room.radii, half=room.half,
                  hidden=room.hidden, ghost=room.ghost, end=body.pos, end_yaw=body.heading)
    return list(score(seeds, layout, errors, arm, traces)), traces


def score(seeds, layout, errors, arm, log):
    rest = log["asleep"].sum(axis=0)
    seconds = LIMIT - rest
    delta = log["disc"] - log["end"]
    gap = np.linalg.norm(delta, axis=1)
    overlap = landing.overlap(forage2d.turned(delta, -log["end_yaw"]))
    push = log["touch"].sum(axis=0) * world2d.DT
    blows = log["blows"].sum(axis=0)
    spent = log["cost"].sum(axis=0)
    taken = np.maximum(0., rest - forage2d.SIT) / CHARGE * (gap < PAD)
    net = taken - spent
    fitness = forage2d.energy_of(0., .60 + net, .60, push, log["impacts"].sum(axis=0), .01, 1., LIFE)
    for i, seed in enumerate(seeds):
        end = min(LIMIT, seconds[i] + 1)
        known = np.flatnonzero(np.isfinite(log["target"][:end, i, 0]))
        belly = rest[i] > 0 and overlap[i] >= 0.
        why = log["reason"][:end, i]
        yield dict(seed=seed, start="long" if seed % 2 else "short", layout=layout, errors=errors, arm=arm,
                   distance=log["disc"][i, 0], heading=log["yaw"][0, i], offset=log["centres"][i, 0, 1],
                   hidden=int(log["hidden"][0, i]), ghost=int(log["ghost"][0, i]),
                   seconds=seconds[i], timeout=int(rest[i] == 0), seen=int(log["seen"][:end, i].sum()),
                   confirmed=int(bool(len(known))), confirmation=known[0] if len(known) else None,
                   changed=int(log["changed"][:, i].sum()), avoids=int((why == belief_step.AVOID).sum()),
                   mat_checks=int((why == belief_step.CHECK_MAT).sum()),
                   path_checks=int((why == belief_step.CHECK_PATH).sum()),
                   touch=int(push[i] > 0.), push=round(push[i], 1), blows=blows[i], gap=gap[i],
                   overlap=overlap[i] if rest[i] else None, belly=int(belly), clean=int(belly and push[i] == 0.),
                   spent=spent[i], taken=taken[i], net=net[i], fitness=fitness[i])
