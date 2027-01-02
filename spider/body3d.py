"""
A planner2d brain on the six-legged robot in MuJoCo, in its own world: forage2d.run's world as it is (the chargers,
sleep, depleting reserves, the heat, the real camera's blinks, roaming tags, barriers), with the flat world's disc
(world2d.Discs) replaced by the robot walked by a gait in MuJoCo (Body). The sonar and the camera read the robot's
pose there by the flat world's rules (the arena's shapes are the same: every post and box of the flat world is solid in
MuJoCo); touching is MuJoCo's contact with a wall or an obstacle only, never the flat world's margin (the judge's,
task-and-progress.md), a blow's speed the body's into it along the contact's normal. Then a film of it in 3D, and the episode compared with the flat world's:

    python -m spider.body3d runs/exp68-reserve-0.5-seed1/champion.npz gaits/omni5.npz 2000002 film.mp4

Or how well the brain carries over to six legs, on many arenas at once (from the seed on; score's are 2000000 on):

    python -m spider.body3d runs/exp68-reserve-0.5-seed1/champion.npz gaits/omni5.npz 2000000 --arenas 64 --workers 32

The robot walks at the flat world's speeds (with --real, the real robot's): Body turns the command into the speed the
disc would aim for (world2d.Discs: the gains, the robust spread and the real robot's lean) and asks the gait in MuJoCo
for it (its speeds measured by speeds; omni5 goes a third faster than the real robot), its own creep (forward)
replaced by the flat world's drift (the real robot's, back). Asleep, getting up or flat
(run's still) it stays put, as the real robot lying down does, instead of the gait treading in place.

    python -m spider.body3d --speeds gaits/omni5.npz

A teacher (planner2d film's flags, as pc/teacher.sh films gives them, with the MP4 for its gif) on six legs, the film
three times slower over its first 1000 s:

    SPIDER_FLAT=worlds/flat.json python -m spider.body3d teacher --speed 480 --slow 1000 3 -- \
        runs/exp93-memory/champion.npz 2000143 film.mp4 --teach ... --nominal
"""
import argparse
import math
import os
import queue
import sys
import threading
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spider import forage2d, planner2d, world2d
from spider.forage import TAG, mp4_writer
from spider.walker import CONTROL_HZ, Walker, heading
from spider.wander import HEIGHT, arena_xml


# omni5 in MuJoCo (speeds): its speeds at full commands, turn (rad/s), forward, back and sideways (m/s), growing in step
# with the command; and its creep at no command (turn, forward, sideways), steady over seeds: forward, where the real
# robot's creeps back (world2d's drift).
GAIT_SPEEDS = (math.radians(29.2), 0.198, 0.202, 0.096)
GAIT_CREEP = (math.radians(0.07), 0.0039, 0.0004)


def speeds(walking, seconds=12.0):
    """The gait's speeds in MuJoCo at full commands and its creep at none, as GAIT_SPEEDS and GAIT_CREEP have them,
    measured after the first 2 s."""
    g = np.load(walking)

    def walk(command, seconds):
        w = Walker()
        poses = []
        w.episode(g["params"], int(g["hidden"]), 1, seconds, randomise=False, kind=str(g["brain"]), task="omni",
                  steer=lambda d, k: np.array(command, float),
                  on_step=lambda d: poses.append((d.qpos[:2].copy(), heading(d.xmat[w.body].reshape(3, 3)))))
        poses = poses[2 * CONTROL_HZ:]
        t = (len(poses) - 1) / CONTROL_HZ
        h = np.unwrap([p[1] for p in poses])
        c, s = math.cos(h[0]), math.sin(h[0])
        step = poses[-1][0] - poses[0][0]
        return np.array([h[-1] - h[0], c * step[0] + s * step[1], -s * step[0] + c * step[1]]) / t

    full = tuple(abs(walk(command, seconds)[axis]) for command, axis in
                 (((1, 0, 0), 0), ((0, 1, 0), 1), ((0, -1, 0), 1), ((0, 0, 1), 2)))
    return full, tuple(walk((0, 0, 0), 3 * seconds))


class Body(world2d.Discs):
    """One episode's robot in MuJoCo, as world2d.Discs is to forage2d.run: move steps it DT on with the command, the
    gait walking it; pos and heading are its body's, in the flat world's frame. Every post of the flat world (any
    radius: the outline's, barriers, doors, chairs' legs, furniture) is a cylinder in MuJoCo, unless a box of the flat
    (flat.boxes) holds its centre, rising when run gives it a radius. Touching is MuJoCo's contact with them only (no
    margin), its impact the body's speed into them along the contact's normal (world2d.Discs.impact's); the judge's
    price, blows and touching (ledger, each DT) from forage2d.Contacts on every physics step, each part of the body
    apart at its speed into the obstacle. Keeps the pose
    of every control step (poses) for a film."""

    def __init__(self, seeds, b, robust=False, arena=None, margin=0.0, real=False, walking=None, seconds=None):
        assert b * len(seeds) == 1, "one episode at a time"
        self.thread = None
        super().__init__(seeds, b, robust, arena, margin, real)
        self.seed = seeds[0]
        # The flat world starts the robot at the middle facing its heading; MuJoCo's faces along x: the arena turns.
        self.turn = -float(self._heading[0])
        c, s = math.cos(self.turn), math.sin(self.turn)
        self.rotation = np.array([[c, -s], [s, c]])
        home = os.environ.get("SPIDER_FLAT")
        walls = ""
        self.posts = np.arange(self.radii.shape[1])
        if home:
            # A flat (spider/flat.py): its walls and fixtures as boxes in MuJoCo, and the posts no box holds whole
            # (chairs' legs, doors that swing, furniture, a post jutting out of a box: held) as cylinders.
            from spider import flat
            self.home = flat.load(home)
            self.start = flat.start(self.home, self.seed)
            walls = home_xml(self.home, self.start, self.turn)
            solid = np.array(flat.boxes(self.home)[0], float).reshape(-1, 5)
            solid[:, :2] -= self.start
            self.posts = np.flatnonzero(~held(self.centres[0], self.radii[0], solid,
                                              np.array(self.home["outline"], float) - self.start))
        radii = self.radii[0, self.posts]
        xml = arena_xml(self.seed, self.turn, (self.half, self.centres[:, self.posts],
                                               np.where(radii > 0, radii, forage2d.BARRIER_POST)[None])) + walls
        self.walker = Walker(world=xml)
        m = self.walker.model
        self.obstacles = [m.geom(f"arena_obstacle{i}").id for i in range(len(self.posts))]
        self.solid = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("arena")}
        # The judge's obstacles (a blow counts once an obstacle): a box of the flat is one (a wall, a fixture); its
        # posts go to the part they stand for (flat.owners: a table's legs one table), each chair's four legs one chair.
        self.label = {m.geom(f"arena_home{i}").id: ("part", i) for i in range(len(flat.boxes(self.home)[0]))} \
            if home else {}
        owner = flat.owners(self.home, flat.closed_doors()) if home else np.zeros(0, int)
        for g, p in zip(self.obstacles, self.posts):
            self.label[g] = (("part", int(owner[p])) if owner[p] >= 0 else ("furniture", int(-1 - owner[p]))) \
                if p < len(owner) else ("chair", int((p - len(owner)) // 4)) if home else ("post", int(p))
        self.fixture = flat.boxes(self.home)[1] if home else []
        self.contacts = forage2d.Contacts()
        self.paused = 0.0  # the seconds the physics stood still (lying), for Contacts' clock
        self.tally = np.zeros(3)  # this DT's starts' price, blows and seconds touching awake (forage2d.run's ledger)
        self._jacobian = np.zeros((3, m.nv))
        self.raised = None
        self.gait = np.load(walking)
        self.seconds = seconds
        self.command = np.zeros(3)
        self.poses = []
        self.keep_poses = True  # a film's; a week's would hold gigabytes (the addendum, item 19)
        self.fell = self.toppled = False
        self.error = None
        self.contact, self.speed = False, 0.0
        self.time, self.until, self.clock = 0.0, 0.0, 0.0
        self.still = np.zeros(1, bool)
        self.go, self.done = queue.Queue(), queue.Queue()
        self.velocity = np.zeros((1, 3))

    def blow_kinds(self):
        """The life's blows by what was struck: a wall (a closed door too), a fixture (its box or a post of it),
        furniture standing apart (a table's legs), a chair's legs, or anything else."""
        kinds = dict.fromkeys(BLOW_KINDS, 0)
        for (kind, i), n in self.contacts.struck.items():
            if kind == "part":
                kind = "fixture" if i < len(self.fixture) and self.fixture[i] else "wall"
            kinds[kind if kind in kinds else "other"] += n
        return kinds

    @property
    def fallen(self):
        """Whether the body has fallen (forage2d.run ends its life)."""
        return np.array([self.toppled])

    # Discs sets these as it starts; then they are MuJoCo's.
    @property
    def pos(self):
        if self.thread is None:
            return self._pos
        return (self.walker.data.qpos[:2] @ self.rotation)[None]

    @pos.setter
    def pos(self, value):
        self._pos = np.asarray(value, float)

    @property
    def heading(self):
        if self.thread is None:
            return self._heading
        return np.array([heading(self.walker.data.xmat[self.walker.body].reshape(3, 3)) - self.turn])

    @heading.setter
    def heading(self, value):
        if self.thread is None:
            self._heading = np.atleast_1d(np.asarray(value, float))

    def _walk(self):
        g = self.gait
        try:
            self.walker.episode(g["params"], int(g["hidden"]), self.seed, self.seconds + 1.0, randomise=False,
                                on_step=self._step, kind=str(g["brain"]), task="omni", steer=lambda d, k: self.command,
                                on_substep=self._substep)
        except BaseException as e:
            self.error = e  # raised again in move, not left waiting for this thread
            self.done.put(None)
            return
        # The walker stops as the body falls (walker.py) or its time (a second past the life's) is up.
        self.fell = True
        self.toppled = self.time < self.seconds
        self.done.put(None)

    def _substep(self, d, before):
        """The judge's touches on a physics step: each part of the body touching an obstacle, its speed into it the
        normal part of their relative velocity (the obstacles stand still) just before the step (before: qvel then),
        at the contact's point."""
        m = self.walker.model
        touching = {}
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.solid) == (c.geom2 in self.solid):
                continue
            # The normal points from geom1 to geom2: from the part into the obstacle if the part is geom1.
            part, obstacle, sign = (c.geom1, c.geom2, 1.0) if c.geom2 in self.solid else (c.geom2, c.geom1, -1.0)
            mujoco.mj_jac(m, d, self._jacobian, None, c.pos, m.geom_bodyid[part])
            speed = sign * float(self._jacobian @ before @ c.frame[:3])
            key = part, self.label.get(obstacle, ("geom", obstacle))
            touching[key] = max(touching.get(key, -math.inf), speed)
        self.tally += self.contacts.step(touching, d.time + self.paused, m.opt.timestep)

    def _step(self, d):
        if self.keep_poses:
            self.poses.append(d.qpos.copy())
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.solid or c.geom2 in self.solid:
                # The normal points from geom1 to geom2: into the obstacle if that is geom2. Only across the floor.
                normal = c.frame[:2] * (-1.0 if c.geom1 in self.solid else 1.0)
                length = math.hypot(*normal)
                self.contact = True
                if length > 1e-9:
                    self.speed = max(self.speed, float(d.qvel[:2] @ normal) / length)
        self.time += 1 / CONTROL_HZ
        if self.time >= self.until - 1e-9:
            self.done.put(None)
            self.go.get()

    def move(self, command):
        """One step of DT with the command; returns whether the robot touched something, as Discs.move does."""
        up = self.radii[0, self.posts] > 0
        if self.raised is None or (up != self.raised).any():
            m = self.walker.model
            for g, r in zip(self.obstacles, up):
                m.geom_pos[g, 2] = HEIGHT / 2 if r else -2 * HEIGHT
            self.raised = up
        self.contact, self.speed = False, 0.0
        self.tally = np.zeros(3)
        steps = round((self.clock + forage2d.DT) * CONTROL_HZ) - round(self.clock * CONTROL_HZ)
        self.clock += forage2d.DT
        if self.still[0] and self.thread is not None:
            if self.keep_poses:
                self.poses += [self.poses[-1]] * steps
            self.paused += steps / CONTROL_HZ
        elif not self.fell:
            self.command = self.gait_command(np.asarray(command, float)[0, :3])
            self.until += forage2d.DT
            if self.thread is None:
                self.thread = threading.Thread(target=self._walk, daemon=True)
                self.thread.start()
            else:
                self.go.put(None)
            self.done.get()
            if self.error is not None:
                raise self.error
        # The flat world's disc's velocity at the command: what the gait walks free, for forage2d.run's SPIDER_STALL
        # (the real robot's dead reckoning walks on at it while pushing on something); lying, run sets it 0.
        self.walk_free(np.asarray(command, float)[:, :3])
        self.impact = np.array([self.speed if self.contact else -1.0])
        self.ledger = self.tally[:, None]
        self.still = np.zeros(1, bool)
        return np.array([self.contact])

    def gait_command(self, command):
        """The gait's command for the speed the flat world's disc would aim for at this command, drift included."""
        turn, forward, side = command
        gains = self.gains[0]
        target = np.array([turn * world2d.TURN * gains[0] + self.skew[0, 0] * abs(turn) + self.skew[0, 1] * max(
            forward, 0.0), forward * (world2d.FORWARD if forward > 0 else world2d.BACK) * gains[1],
                           side * world2d.SIDE * gains[2]])
        # The flat world's drift (the real robot's creep) instead of the gait's own.
        cross = np.array([1 + world2d.TURN_DRIFT_SIDE * abs(side), 1.0, 1 + world2d.SIDE_DRIFT_TURN * abs(turn)])
        want = target + self.drift[0] * cross - GAIT_CREEP
        turn_speed, forward_speed, back_speed, side_speed = GAIT_SPEEDS
        gain = (turn_speed - GAIT_CREEP[0], forward_speed - GAIT_CREEP[1] if want[1] > 0 else back_speed + GAIT_CREEP[1],
                side_speed - GAIT_CREEP[2])
        return np.clip(want / gain, -1.0, 1.0)


def in_boxes(points, boxes, tolerance=1e-6):
    """Which points (n x 2) lie in any of the boxes, edges included: [x0, y0, x1, y1] each, or turned rectangles
    [cx, cy, hx, hy, angle] (flat.boxes)."""
    b = np.asarray(boxes, float).reshape(-1, np.shape(boxes)[-1] if np.size(boxes) else 4)
    if b.shape[1] == 4:
        b = np.column_stack([(b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]) / 2, np.zeros(len(b))])
    rel = points[:, None, :] - b[None, :, :2]
    c, s = np.cos(b[:, 4]), np.sin(b[:, 4])
    along, across = rel[..., 0] * c + rel[..., 1] * s, -rel[..., 0] * s + rel[..., 1] * c
    return ((np.abs(along) <= b[:, 2] + tolerance) & (np.abs(across) <= b[:, 3] + tolerance)).any(axis=1)


def held(centres, radii, boxes, outline=None, tolerance=1e-3):
    """Which posts (centres n x 2, radii n) the boxes hold whole: every point of the disc's edge (but tolerance m) in
    one of them, or off the floor (outside the outline, a polygon, if given). A post only partly in the boxes (as an
    outline's post at a corner that juts into a room) stands solid beside them in MuJoCo."""
    from matplotlib.path import Path as Polygon

    angle = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.stack([np.cos(angle), np.sin(angle)], -1)
    edge = (centres[:, None] + np.maximum(radii - tolerance, 0.0)[:, None, None] * ring[None]).reshape(-1, 2)
    ok = in_boxes(edge, boxes, tolerance)
    if outline is not None:
        ok |= ~Polygon(outline).contains_points(edge, radius=0.0)
    return in_boxes(centres, boxes, tolerance) & ok.reshape(len(centres), -1).all(axis=1)


def home_xml(home, start, turn):
    """A flat's walls and fixtures (spider/flat.py) as MJCF boxes, the start at the origin, turned by the angle as
    arena_xml turns the arena."""
    from spider import flat
    c, s = math.cos(turn), math.sin(turn)
    style = 'contype="1" conaffinity="2" group="1" friction="0.5 0.02 0.001"'
    geoms = []
    for i, (box, fixture) in enumerate(zip(*flat.boxes(home))):
        cx, cy, hx, hy, angle = box
        x, y = cx - start[0], cy - start[1]
        rgba = "0.75 0.68 0.55 1" if fixture else "0.55 0.45 0.35 1"
        geoms.append(f'<geom name="arena_home{i}" type="box" pos="{c * x - s * y} {s * x + c * y} {HEIGHT / 2}" '
                     f'size="{hx} {hy} {HEIGHT / 2}" euler="0 0 {math.degrees(turn + angle)}" '
                     f'rgba="{rgba}" {style}/>')
    return "\n    " + "\n    ".join(geoms)


# The film's trail: the last this many seconds. Dockings are rings of RING_RADIUS m, a plate seen through them. A
# following camera looks at where the robot has been over the last FOLLOW seconds.
TRAIL = 600.0
RING_RADIUS = 0.1
FOLLOW = 30.0
FLOOR_HALF = 25.0
RING = RING_RADIUS * np.array([[math.cos(a), math.sin(a)] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])


def episode(brain, walking, seed, nominal=False, seconds=None, know_chargers=None):
    """The brain's episode in the arena of the seed (its run's world, score's robust one unless nominal), on the
    six-legged robot in MuJoCo: its world settings, score, track (as planner2d film's), stats and the Body."""
    args = planner2d.settings(brain, argparse.Namespace(brain=brain, seed=seed, device="cpu", nominal=nominal))
    if seconds:
        args.seconds = seconds
    if know_chargers is not None:
        args.know_chargers = know_chargers
    bodies = []

    def body(*a):
        bodies.append(Body(*a, walking=walking, seconds=args.seconds))
        return bodies[-1]

    model = planner2d.Model(args.model, "cpu")
    stats = {}
    fitness, track = planner2d.run(model, planner2d.brain_params(args), [seed], args, record=True,
                                   robust=not nominal, device="cpu", stats=stats, body=body)
    return args, float(fitness.mean()), {k: np.asarray(v[0]) for k, v in track.items()}, stats, bodies[0]


def fit_distance(points, lookat, azimuth, elevation, fovy, aspect, room=0.8):
    """The free camera's least distance from lookat at which every point (n x 3, MuJoCo's frame; angles in degrees)
    falls within the middle room share of the picture both ways."""
    az, el = math.radians(azimuth), math.radians(elevation)
    forward = np.array((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    half_y = math.tan(math.radians(fovy) / 2) * room
    half_x = half_y * aspect
    rel = np.asarray(points, float) - np.asarray(lookat, float)
    # A point at depth z = distance + rel . forward shows within the room while |rel . right| <= half_x z (and up).
    need = np.maximum(np.abs(rel @ right) / half_x, np.abs(rel @ up) / half_y) - rel @ forward
    return float(need.max())


def film(body, track, args, out, title, speed=20.0, size=(1280, 720), fps=25, view_distance=None, elevation=-70.0,
         azimuth=0.0, slow=None, follow=False):
    """The episode in 3D, the robot as it walked (body's poses) and the world as the track has it, into out (MP4):
    yellow plates are chargers, grey ones empty (dark) chargers (no tags on the walls with SPIDER_MATS); the trail over
    the last TRAIL seconds blue with a full battery, red with an empty one; dockings orange rings, the plate seen
    through them. slow: (seconds, factor), the film that many times slower until then. follow: the camera looks at
    where the robot has been over the last FOLLOW seconds, not at the flat's middle. It ends 10 s after the battery
    runs out."""
    m, d = body.walker.model, body.walker.data
    pad, dock_out = args.pad, args.dock_out or forage2d.DOCK
    # The episode is over, so the floor may change for the eye alone: its checks turned with the flat's walls and the
    # plane wider than any flat (MuJoCo draws a plane only within its size; its third size is the drawn grid's step).
    floor = m.geom("floor").id
    # A world body's geom keeps the pose it was compiled with (mj_forward does not read geom_quat), so the turned
    # floor is written into the data before each frame is drawn.
    floor_mat = np.zeros(9)
    mujoco.mju_quat2Mat(floor_mat, np.array((math.cos(body.turn / 2), 0.0, 0.0, math.sin(body.turn / 2))))
    m.geom_size[floor] = (FLOOR_HALF, FLOOR_HALF, 1.0)
    renderer = mujoco.Renderer(m, size[1], size[0])
    view = mujoco.MjvCamera()
    view.distance, view.elevation = view_distance or 4.9, elevation
    view.azimuth = 90 + math.degrees(body.turn) + azimuth
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    per_step = forage2d.DT * CONTROL_HZ
    frame_every = max(1, round(speed * CONTROL_HZ / fps))
    slow_until, slow_by = slow or (0.0, 1.0)
    slow_every = max(1, round(speed / slow_by * CONTROL_HZ / fps))
    writer = mp4_writer(out, size, speed * CONTROL_HZ / frame_every)
    font, small = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    mj = body.rotation
    path = track["pos"] @ mj.T

    def geom(scene, kind, size_, pos, rotation, rgba):
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size_, float), np.asarray(pos, float),
                                np.asarray(rotation, float).ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1

    # It ends 10 s after the battery runs out: the robot lies there from then on.
    flat = np.flatnonzero(track["battery"] <= 0)
    end = len(body.poses) if len(flat) == 0 else min(len(body.poses), round((flat[0] + 100) * per_step))
    wall_normals = forage2d.world([body.seed], args.foods, bool(getattr(args, "apart", False)))[2][0] @ mj.T
    # A flat is looked at from its middle; an arena from the start.
    middle = np.zeros(2)
    if getattr(body, "home", None) is not None:
        outline = np.array(body.home["outline"], float)
        middle = ((outline.min(axis=0) + outline.max(axis=0)) / 2 - body.start) @ mj.T
        # The flat world's square fence (world2d's walls, 0.3 m past the farthest post) only matters to a robot that
        # got out of the flat: not drawn.
        for i in range(4):
            m.geom_rgba[m.geom(f"arena_wall{i}").id, 3] = 0.0
        if view_distance is None:
            corners = (outline - body.start) @ mj.T
            corners = np.vstack([np.c_[corners, np.full(len(corners), z)] for z in (0.0, HEIGHT)])
            view.distance = fit_distance(corners, (*middle, 0.0), view.azimuth, elevation, m.vis.global_.fovy,
                                         size[0] / size[1])
    k = 0
    while k < end:
        i = min(int(k / per_step), len(path) - 1)
        every = slow_every if i * forage2d.DT < slow_until else frame_every
        shown = speed * every / frame_every
        d.qpos[:] = body.poses[k]
        for g, r in zip(body.obstacles, track["radii"][i]):
            m.geom_pos[g, 2] = HEIGHT / 2 if r > 0 else -2 * HEIGHT
        mujoco.mj_forward(m, d)
        d.geom_xmat[floor] = floor_mat
        view.lookat[:] = (*(path[max(0, i - round(FOLLOW / forage2d.DT)):i + 1].mean(axis=0) if follow else middle),
                          0.0)
        renderer.update_scene(d, view, options)
        scene = renderer.scene
        tags, normals = track["tags"][i] @ mj.T, wall_normals
        for t, n, gone in zip(tags, normals, track["gone"][i]):
            a = math.atan2(n[1], n[0])
            turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            dark = gone > 0
            if not forage2d.MATS:
                geom(scene, mujoco.mjtGeom.mjGEOM_BOX, (0.005, TAG, TAG), (*(t + 0.025 * n), HEIGHT / 2), turn,
                     (0.15, 0.15, 0.15, 1) if dark else (0.15, 0.55, 0.2, 1))
            geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (pad, 0.002, 0), (*(t + dock_out * n), 0.002), np.eye(3),
                 (0.35, 0.35, 0.3, 1) if dark else (1, 0.95, 0.45, 1))
        first = max(0, i - round(TRAIL / forage2d.DT))
        for q, b in zip(path[first:i + 1:20], track["battery"][first:i + 1:20]):
            b = min(max(b, 0.0), 1.0)
            geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.012, 0, 0), (*q, 0.006), np.eye(3),
                 (0.9 * (1 - b) + 0.1 * b, 0.25, 0.9 * b + 0.1 * (1 - b), 0.8))
        for e in np.flatnonzero(track["ate"][:i + 1]):
            for u, v in zip(RING, np.roll(RING, 1, axis=0)):
                if scene.ngeom < scene.maxgeom:
                    mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012,
                                         np.array([*(path[e] + u), 0.008]), np.array([*(path[e] + v), 0.008]))
                    scene.geoms[scene.ngeom].rgba[:] = (1.0, 0.55, 0.0, 1.0)
                    scene.ngeom += 1
        image = Image.fromarray(renderer.render()).convert("RGBA")
        shade = Image.new("RGBA", image.size)
        ImageDraw.Draw(shade).rectangle((0, 0, size[0], 70), fill=(255, 255, 255, 200))
        ImageDraw.Draw(shade).rectangle((0, size[1] - 42, size[0], size[1]), fill=(255, 255, 255, 200))
        image = Image.alpha_composite(image, shade).convert("RGB")
        draw = ImageDraw.Draw(image)
        b = min(max(float(track["battery"][i]), 0.0), 1.0)
        status = ("battery flat" if b <= 0 else "asleep" if track["asleep"][i] else
                  "overheated" if track["overheated"][i] else "")
        draw.text((14, 10), title, fill=(20, 20, 20), font=font)
        draw.text((14, 38), f"{i * forage2d.DT:5.0f} s   battery {b * 100:3.0f} %   {track['temperature'][i]:3.0f} °C   "
                            f"dockings {track['ate'][:i + 1].sum()}   asleep {track['asleep'][:i + 1].sum() * forage2d.DT:.0f} s"
                            f"   {shown:.0f}x real time   {status}", fill=(20, 20, 20), font=font)
        draw.text((14, size[1] - 36), "yellow: charger   grey: empty charger   orange ring: docking   "
                                      "trail: blue full battery, red empty", fill=(60, 60, 60), font=small)
        draw.rectangle((14, size[1] - 12, 14 + int(b * (size[0] - 28)), size[1] - 4),
                       fill=(40, 170, 60) if b > 0.25 else (210, 50, 40))
        writer.stdin.write(np.asarray(image).tobytes())
        k += every
    renderer.close()
    writer.stdin.close()
    writer.wait()


def compare(job):
    """(brain, walking, seed, nominal, seconds, know_chargers): the episode's numbers on six legs and flat, for a
    process pool."""
    brain, walking, seed, nominal, seconds, know_chargers = job
    world, fitness, track, stats, body = episode(brain, walking, seed, nominal, seconds, know_chargers)
    model = planner2d.Model(world.model, "cpu")
    flat_stats = {}
    flat, flat_track = planner2d.run(model, planner2d.brain_params(world), [seed], world, record=True,
                                     robust=not nominal, device="cpu", stats=flat_stats)
    flat_track = {k: np.asarray(v[0]) for k, v in flat_track.items()}

    def numbers(fitness, track):
        return dict(score=fitness, lived=(track["battery"] > 0).sum() * forage2d.DT,
                    died=float((track["battery"] <= 0).any()), charges=int(track["ate"].sum()),
                    touching=track["touched"].sum() * forage2d.DT, asleep=track["asleep"].sum() * forage2d.DT)

    return seed, body.fell, numbers(fitness, track), numbers(float(flat.mean()), flat_track)


def carry_over(args):
    """compare on args.arenas arenas from args.seed: each arena's numbers, then the means and the score's loss."""
    from multiprocessing import Pool
    jobs = [(args.brain, args.walking, seed, args.nominal, args.seconds, args.know_chargers)
            for seed in range(args.seed, args.seed + args.arenas)]
    keys = ("score", "lived", "died", "charges", "touching", "asleep")
    print("arena    fell  " + "  ".join(f"{k:>8} 3d {k:>8} 2d" for k in keys), flush=True)
    results = []
    with Pool(args.workers) as pool:
        for seed, fell, mj, flat in pool.imap(compare, jobs, chunksize=1):
            results.append((seed, fell, mj, flat))
            print(f"{seed}  {'yes' if fell else ' no'}   " + "  ".join(f"{mj[k]:11.2f} {flat[k]:11.2f}" for k in keys),
                  flush=True)
    n = len(results)
    for k in keys:
        a, b = (np.array([r[i][k] for r in results]) for i in (2, 3))
        diff = a - b
        print(f"{k:>8}: six legs {a.mean():8.2f} ± {a.std(ddof=1) / math.sqrt(n):.2f}, flat {b.mean():8.2f} ± "
              f"{b.std(ddof=1) / math.sqrt(n):.2f}, difference {diff.mean():+8.2f} ± {diff.std(ddof=1) / math.sqrt(n):.2f}")
    print(f"fell in {sum(r[1] for r in results)} of {n} arenas; died: six legs {sum(r[2]['died'] for r in results):.0f}, "
          f"flat {sum(r[3]['died'] for r in results):.0f}")


def teacher(argv):
    """planner2d film's arguments (a teacher's flags and world, as pc/teacher.sh films gives them; its gif is the MP4
    here) on six legs, with this module's film options before them."""
    own = argparse.ArgumentParser(prog="spider.body3d teacher", allow_abbrev=False)
    own.add_argument("--walking", default="gaits/omni5.npz", help="the gait")
    own.add_argument("--speed", type=float, default=20, help="times real time")
    own.add_argument("--slow", type=float, nargs=2, metavar=("SECONDS", "FACTOR"),
                     help="the film that many times slower until then")
    own.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    own.add_argument("--distance", type=float, help="the camera's distance from the flat's middle (m; default: the "
                     "whole flat in the picture)")
    own.add_argument("--elevation", type=float, default=-70.0, help="the camera's elevation (degrees)")
    own.add_argument("--azimuth", type=float, default=0.0, help="the camera turned about the flat (degrees)")
    own.add_argument("--follow", action="store_true", help="the camera follows the robot (film's follow)")
    own.add_argument("--each", help="append the arena's numbers on six legs and, the same arena, flat (flat_*) to this "
                     "TSV")
    own.add_argument("--arenas", type=int, help="with --each: this many arenas from the seed on, a process each")
    own.add_argument("--workers", type=int, default=4, help="with --arenas: processes at once")
    own.add_argument("--journal", help="with --each: the life's journal (forage2d.run's, gzipped TSV) into this "
                     "directory, its path in the row")
    own.add_argument("--no-flat", action="store_true", help="with --each: no run of the same arena in the flat world "
                     "beside (its flat_ columns left out; a week's, the addendum, item 19)")
    own.add_argument("--idle", choices=IDLE, help="instead of the brain, the do-nothing one in the same world and "
                     "arenas: still stands awake till its battery is empty, lie lies down at once where it starts "
                     "(the addendum, item 7)")
    mine, rest = own.parse_known_args(argv)
    if mine.arenas:
        if not mine.each:
            own.error("--arenas needs --each")
        arenas(mine, rest)
        return

    def six_legs(args):
        if args.threads:
            planner2d.limit_threads(args.threads)
        args = planner2d.settings(args.brain, args)
        bodies, stats = [], {}

        # The step by step record and the body's poses only for a film or its trace: a 2-hour life's full record
        # holds about 2 GB, a week's poses alone about 9 (the addendum, item 19); the numbers come from stats.
        filming = args.gif != "-" or bool(args.trace)

        def body(*a):
            bodies.append(Body(*a, walking=mine.walking, seconds=args.seconds))
            bodies[-1].keep_poses = filming
            return bodies[-1]

        model = planner2d.Model(args.model, "cpu")
        agent = Idle(mine.idle) if mine.idle else None
        journal = [] if mine.journal else None
        got = planner2d.run(model, planner2d.brain_params(args), [args.seed], args, record=filming,
                            robust=not args.nominal, device="cpu", stats=stats, body=body, agent=agent,
                            journal=journal)
        fitness, track = got if filming else (got, None)
        score = float(np.ravel(fitness)[0])
        one = lambda key: float(np.ravel(stats[key])[0])  # noqa: E731
        print(f"six legs{' (fell)' if bodies[0].toppled else ''}: score {score:.6g}, lived {one('lived'):.0f} s, "
              f"{one('meals'):.0f} dockings, touching {one('contact'):.0f} s, asleep {one('asleep'):.0f} s")
        if filming:
            track = {k: np.asarray(v[0]) for k, v in track.items()}
        if args.trace:
            planner2d.write_trace(track, args.trace)
        if mine.each:
            # The life's length and the prices score went by (touch_price a second touching, blow_price a blow; in
            # the score's units: batteries with --fitness energy), so a report prices the causes as score did.
            collision, hit = planner2d.prices(args)
            prices = dict(seconds=args.seconds, blow_price=hit, touch_price=collision * (
                forage2d.walking_drain(args.life) if args.fitness == "energy" else 1.0))

            def numbers(score, stats):
                # end: 0 lived to its end, 1 the battery ran flat, 2 it fell (forage2d.run's end_cause).
                end = int(np.ravel(stats["end_cause"])[0])
                return dict(score=score, lived=float(np.ravel(stats["lived"])[0]), died=int(end == 1), end=end,
                            dockings=int(np.ravel(stats["meals"])[0]), touching=float(np.ravel(stats["contact"])[0]),
                            asleep=float(np.ravel(stats.get("asleep", [0.0]))[0]),
                            blows=float(np.ravel(stats.get("blows", [np.nan]))[0]),
                            paid=float(np.ravel(stats.get("paid", [np.nan]))[0]),
                            touching_awake=float(np.ravel(stats.get("contact_awake", [np.nan]))[0]), **prices)

            world = "nominal" if args.nominal else "robust"
            row = dict(seed=args.seed, flat=os.environ.get("SPIDER_FLAT", ""), brain=mine.idle or (
                args.brain if args.brain in planner2d.ORACLES else "teacher"),
                       config=config(mine, rest), commit=commit(), world=world, fell=int(bodies[0].toppled),
                       **numbers(score, stats),
                       **{f"blows_{k}": n for k, n in bodies[0].blow_kinds().items()})
            if journal is not None:
                Path(mine.journal).mkdir(parents=True, exist_ok=True)
                flat_name = Path(row["flat"]).stem or "square"
                row["journal"] = str(Path(mine.journal) / f"{flat_name}-{world}-{args.seed}.tsv.gz")
                forage2d.write_journal(journal, row["journal"])
            if not mine.no_flat:
                flat_stats = {}
                flat = planner2d.run(model, planner2d.brain_params(args), [args.seed], args, robust=not args.nominal,
                                     device="cpu", stats=flat_stats, agent=agent)
                row.update({f"flat_{k}": v for k, v in numbers(float(np.ravel(flat)[0]), flat_stats).items()})
            new = not Path(mine.each).exists()
            with open(mine.each, "a") as f:
                if new:
                    f.write("\t".join(row) + "\n")
                f.write("\t".join(str(v) for v in row.values()) + "\n")
        if args.gif != "-":
            title = args.title or f"{Path(args.brain).parent.name} on six legs in MuJoCo, arena {args.seed}"
            film(bodies[0], track, args, args.gif, title, mine.speed, tuple(mine.size), view_distance=mine.distance,
                 elevation=mine.elevation, azimuth=mine.azimuth, slow=mine.slow, follow=mine.follow)
            print(args.gif)

    planner2d.film = six_legs
    sys.argv[1:] = ["film"] + rest
    planner2d.main()


IDLE = ("still", "lie")
BLOW_KINDS = ("wall", "fixture", "furniture", "chair", "other")


def config(mine, rest):
    """The judge's and the brain's settings an --each row ran by, the same for every arena of a set (legs_report checks
    it): the world's SPIDER_ settings but the flat, the gait, --idle and film's arguments but the seed and the GIF."""
    env = sorted(f"{k}={v}" for k, v in os.environ.items() if k.startswith("SPIDER_") and k != "SPIDER_FLAT")
    return " ".join([*env, f"--walking={mine.walking}", f"--idle={mine.idle or ''}", rest[0], *rest[3:]])


def commit():
    """The code's commit ("" outside git), with + when it has changes not committed."""
    import subprocess
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."], cwd=here.parent,
                               capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    return head + ("+" if dirty else "")


class Idle:
    """The do-nothing brains (IDLE) as forage2d.run's agent: no walk, and the wish to lie (its fourth command) never
    (still) or always (lie)."""

    copies = 1

    def __init__(self, kind):
        self.wish = 1.0 if kind == "lie" else -1.0

    def __call__(self, o):
        command = np.zeros((len(o["battery"]), 4))
        command[:, 3] = self.wish
        return command


def arenas(mine, rest):
    """body3d teacher --each on mine.arenas arenas from the seed (rest[1]) on, mine.workers at once, their rows into
    mine.each in the seeds' order."""
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    first = int(rest[1])
    with tempfile.TemporaryDirectory() as tmp:
        def one(seed):
            out = os.path.join(tmp, f"{seed}.tsv")
            idle = (["--idle", mine.idle] if mine.idle else []) + (["--journal", mine.journal] if mine.journal else []) \
                + (["--no-flat"] if mine.no_flat else [])
            done = subprocess.run([sys.executable, "-m", "spider.body3d", "teacher", "--walking", mine.walking, *idle,
                                   "--each", out, rest[0], str(seed), *rest[2:]], capture_output=True, text=True)
            print(f"{seed}: {(done.stdout.strip().splitlines() or [''])[-1]}"
                  f"{'' if done.returncode == 0 else ' FAILED ' + done.stderr.strip()[-500:]}", flush=True)
            return out if done.returncode == 0 else None

        with ThreadPoolExecutor(mine.workers) as pool:
            outs = list(pool.map(one, range(first, first + mine.arenas)))
        new = not Path(mine.each).exists()
        with open(mine.each, "a") as f:
            for i, out in enumerate(o for o in outs if o):
                rows = open(out).read().splitlines()
                f.write("\n".join(rows if new and i == 0 else rows[1:]) + "\n")
    failed = sum(o is None for o in outs)
    if failed:
        sys.exit(f"{failed} of {mine.arenas} arenas failed")


def main():
    if sys.argv[1:2] == ["teacher"]:
        teacher(sys.argv[2:])
        return
    if sys.argv[1:2] == ["--speeds"]:
        (turn, forward, back, side), creep = speeds(sys.argv[2])
        print(f"turn {math.degrees(turn):.1f} deg/s, forward {forward:.3f}, back {back:.3f}, sideways {side:.3f} m/s; "
              f"creep: turn {math.degrees(creep[0]):.2f} deg/s, forward {creep[1] * 1000:.1f}, "
              f"sideways {creep[2] * 1000:.1f} mm/s")
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("brain")
    parser.add_argument("walking", help="the gait (gaits/omni5.npz)")
    parser.add_argument("seed", type=int)
    parser.add_argument("mp4", nargs="?")
    parser.add_argument("--title")
    parser.add_argument("--nominal", action="store_true", help="the nominal episode, not score's robust one")
    parser.add_argument("--seconds", type=float, help="instead of the run's episode length")
    parser.add_argument("--know-chargers", type=float, help="instead of the run's (spider.deaths judges at 0)")
    parser.add_argument("--speed", type=float, default=20, help="times real time")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--distance", type=float, help="the camera's distance from the arena's middle (m; default: "
                        "the whole flat in the picture, 4.9 for an arena)")
    parser.add_argument("--elevation", type=float, default=-70.0, help="the camera's elevation (degrees)")
    parser.add_argument("--azimuth", type=float, default=0.0, help="the camera turned about the arena (degrees)")
    parser.add_argument("--arenas", type=int, help="compare six legs with flat on this many arenas from the seed on")
    parser.add_argument("--workers", type=int, default=4, help="with --arenas: processes")
    args = parser.parse_args()
    if args.arenas:
        carry_over(args)
        return
    world, fitness, track, stats, body = episode(args.brain, args.walking, args.seed, args.nominal, args.seconds,
                                                 args.know_chargers)

    def line(name, fitness, track, stats):
        print(f"{name}: score {fitness:.2f}, lived {(track['battery'] > 0).sum() * forage2d.DT:.0f} s, "
              f"{track['ate'].sum()} dockings, touching {track['touched'].sum() * forage2d.DT:.0f} s, "
              f"asleep {track['asleep'].sum() * forage2d.DT:.0f} s" +
              (f", chargers dark {stats['darks'].sum():.0f} times" if "darks" in stats else ""))

    line("MuJoCo" + (" (fell)" if body.fell else ""), fitness, track, stats)
    model = planner2d.Model(world.model, "cpu")
    flat_stats = {}
    flat, flat_track = planner2d.run(model, planner2d.brain_params(world), [args.seed], world, record=True,
                                     robust=not args.nominal, device="cpu", stats=flat_stats)
    line("flat  ", float(flat.mean()), {k: np.asarray(v[0]) for k, v in flat_track.items()}, flat_stats)
    if args.mp4:
        title = args.title or f"{args.brain.split('/')[-2]}, arena {args.seed}, six legs in MuJoCo, score {fitness:.2f}"
        film(body, track, world, args.mp4, title, args.speed, tuple(args.size), view_distance=args.distance,
             elevation=args.elevation, azimuth=args.azimuth)
        print(args.mp4)


if __name__ == "__main__":
    main()
