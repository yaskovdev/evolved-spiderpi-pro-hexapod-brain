"""Exp308. Six legs, a sliding disc and obstacles. Only the scorer sees the contacts."""
import math
from functools import lru_cache

import mujoco
import numpy as np

from robot import settle_trial
from robot.sim_robot import B, K
from spider import belief_return, brains, landing, model, walker, world2d

HZ = walker.CONTROL_HZ
LIMIT, SETTLE = 24, 4
FIRST, REVERSED = 308000, 310000
OFFSETS = (.13, .19, .25, .31)
TRANSFER = ("peg", "gate", "row")
TEST_FIRST = 320000
FURNITURE = dict(contype=1, conaffinity=6, rgba=[.62, .46, .31, 1.], friction=[.5, .02, .001])


def start_index(seed):
    return seed - (REVERSED if seed >= REVERSED else FIRST)


def transfer_posts(layout, seed, distance):
    block, pose = divmod(seed - TEST_FIRST, 12)
    if not 0 <= block < 8 or layout not in TRANSFER:
        raise ValueError("unknown transfer case")
    side = (-1.) ** (pose + block)
    offset = (.15, .21, .27, .33)[block // 2]
    direction = (-1.) ** (pose // 2 + block)
    x = distance / 2.
    centres = [(x, side * offset)]
    if layout == "gate":
        gap = (.72, .84)[(pose + block // 2) % 2]
        centres.append((x + .07 * direction, side * (offset - gap)))
    elif layout == "row":
        centres.append((x + .30, side * (offset + .04 * direction)))
    return centres


def add_mat(spec, centre, *, fixed=False, friction=None):
    if fixed and friction is not None:
        raise ValueError("floor contact needs a movable disc")
    mat = spec.worldbody.add_body(name="mat", pos=[*centre, .0015])
    if not fixed:
        axes = np.eye(3)[:2] if friction is None else np.eye(3)
        for axis in axes:
            mat.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, limited=False,
                          frictionloss=.5 if friction is None else 0., damping=0., armature=0.)
    mat.add_geom(name="mat", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[landing.DISC, .0015, 0.], mass=.15,
                 contype=4, conaffinity=2, rgba=[.48, .86, .14, 1.])
    if friction is not None:
        # Only the floor-disc pair changes. A short time constant can launch the 3 mm disc while sliding.
        spec.add_pair(geomname1="floor", geomname2="mat", condim=3, friction=[friction, friction, 0., 0., 0.],
                      solref=[.02, 1.], solimp=[.99, .99, .001, .5, 2.])


class Room(belief_return.Room):
    mat_friction = None
    camera_delay = 0

    def __init__(self, start, seed, layout, condition, *, posts=None):
        dx, dy = float(start["dx"]), float(start["dy"])
        d = math.hypot(dx, dy)
        self.layout, self.seed, self.condition = layout, seed, condition
        self.fixed = condition == "fixed"
        self.initial = np.array([math.remainder(math.radians(float(start["heading"])) - math.atan2(dy, dx), math.tau)])
        self.disc = np.array([[d, 0.]])
        self.half = np.array([d + .50])
        self.initial_disc = np.array([self.half[0] - .50, 0.])
        index = start_index(seed)
        sign = (-1.) ** (index % 12 + index // 12 + (seed >= REVERSED))
        offset = OFFSETS[index // 12] if 0 <= index < 12 * len(OFFSETS) else 0.
        if not offset and layout != "clear" and layout not in TRANSFER and posts is None:
            raise ValueError("no furniture placement for this seed")
        if posts is not None or layout in TRANSFER:
            centres = posts if posts is not None else transfer_posts(layout, seed, d)
            offset = abs(centres[0][1])
            sign = math.copysign(1., centres[0][1])
            radius = .025
        elif layout == "chair":
            radius = .025
            columns = (d / 2, d / 2 + .38)
            dx = min(abs(d - x) for x in columns)
            # Move the whole chair, not the goal. A post inside the disc can pin it or push it at stand-up.
            if math.hypot(dx, offset) < landing.DISC + radius:
                offset = math.sqrt((landing.DISC + radius + .001) ** 2 - dx ** 2)
            centres = [(x, sign * y) for x in columns for y in (offset, offset + .40)]
        elif layout == "slot":
            centres = [(d / 2, sign * y) for y in (offset, offset - .78)]
            radius = .025
        elif layout == "wall":
            # The frozen camera uses exp305's row of overlapping circles. The physical end is square.
            centres = [(d / 2, sign * (offset + .09 * j)) for j in range(12)]
            radius = .05
        elif layout == "clear":
            centres, radius = [], 0.
        else:
            raise ValueError(layout)
        self.offset = sign * offset
        self.centres = np.array([[*centres, (d, 0.)]])
        self.radii = np.array([[*([radius] * len(centres)), 0.]])
        self.setup([seed], layout, "silent" if condition == "silent" else "persistent")

    def capture(self, t, frames):
        # The first view is current. Later views must use the same exposure for body and sliding disc.
        delay = self.camera_delay if t else 0
        if not np.isscalar(delay):
            delay = delay[t]
        if not 0 <= delay < HZ:
            raise ValueError("camera delay must be less than one decision")
        return self.view(t, frames[-1 - delay])

    def view(self, t, q):
        self.body.pos[0] = q[:2]
        self.body.heading[0] = math.radians(settle_trial.heading(q))
        if not self.fixed:
            self.disc[0] = self.centres[0, -1] = self.initial_disc + q[25:27]
            self.body.centres = self.centres
        return self.sight(t)

    def furnish(self, world):
        box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER

        def obstacle(name, x, y, size, group=2, kind=box):
            world.add_geom(name="arena_" + name, type=kind, pos=[x, y, .25], size=size, group=group, **FURNITURE)

        h = self.half[0]
        for sign in (-1, 1):
            obstacle(f"x{sign}", sign * (h + .02), 0., [.02, h, .25], 1)
            obstacle(f"y{sign}", 0., sign * (h + .02), [h, .02, .25], 1)
        if self.layout not in ("clear", "wall"):
            for i, (x, y) in enumerate(self.centres[0, :-1]):
                obstacle(f"leg{i}", x, y, [.025, .25, 0.], kind=cylinder)
        elif self.layout == "wall":
            x, y = self.centres[0, :-1].mean(axis=0)
            obstacle("end", x, y, [.05, .545, .25])

    def physics(self):
        return self.spec().compile()

    def spec(self):
        spec = mujoco.MjSpec.from_string(model.build_xml())
        # A rigid outline of the raised arm, not measured wrist kinematics. Its mass is already in the body.
        arm = spec.body("body")
        for name, ends in (("mast", [.02, 0., .08, .10, 0., .29]), ("claw", [.10, 0., .29, .27, 0., .23])):
            arm.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=ends, size=[.03, 0., 0.],
                         mass=0., rgba=[.19, .19, .21, 1.])
        self.furnish(spec.worldbody)
        add_mat(spec, self.disc[0], fixed=self.fixed, friction=self.mat_friction)
        return spec


@lru_cache(maxsize=1)
def gait():
    with np.load("gaits/omni5.npz") as saved:
        return brains.BRAINS[str(saved["brain"])](saved["params"], int(saved["hidden"]))


def pulses(angles):
    return np.clip(np.rint(K * angles + B), 0, 1000)


def ray_echo(m, d, origin, axis, groups=None, hit=None):
    x, y, z = axis
    best = world2d.SONAR_MAX
    for angle in world2d.SONAR_RAYS:
        c, s = math.cos(angle), math.sin(angle)
        ray = np.array([c * x - s * y, s * x + c * y, z])
        r = mujoco.mj_ray(m, d, origin, ray, groups, 1, -1, hit)
        if r > 0.:
            best = min(best, r)
    return best


class Body:
    def __init__(self, room, seconds=LIMIT):
        self.m = m = room.physics()
        self.d = d = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self.steps = round(1 / HZ / self.dt)
        self.delay = round(model.SERVO_DELAY / self.dt)
        self.limit, self.lag = model.SERVO_SPEED * self.dt, min(1., self.dt / model.SERVO_TAU)
        self.stand = np.array(model.stand_pose()).ravel()
        self.angles = self.stand.copy()
        self.previous = self.stand.copy()
        self.gravity = None
        self.seconds = seconds
        self.shaking = walker.sensing(room.seed, HZ * seconds, randomise=False)
        self.gyro, self.acc = (m.sensor(k).adr[0] for k in ("gyro", "accelerometer"))
        self.sonar = m.site("sonar").id
        self.bounds = m.jnt_range[1:19]
        self.groups = np.array([0, 1, not room.silent, 0, 0, 0], np.uint8)
        self.hit = np.zeros(1, np.int32)
        self.force = np.empty(6)
        self.labels = self.contact_labels()
        self.touch = np.zeros(round((seconds + SETTLE) / self.dt), np.int16)
        self.obstacle = ""
        self.belly = np.zeros_like(self.touch, bool)
        self.tick = 0
        d.qpos[2] = .15
        a = room.initial[0] / 2
        d.qpos[3:7] = math.cos(a), 0., 0., math.sin(a)
        d.qpos[7:25] = d.ctrl[:] = self.stand
        mujoco.mj_step(m, d, nstep=round(.5 / self.dt))
        mujoco.mj_forward(m, d)
        self.frames = [d.qpos.copy()]

    def contact_labels(self):
        m = self.m
        labels = np.zeros((m.ngeom, m.ngeom), np.int16)
        arena = [i for i in range(m.ngeom) if m.geom(i).name.startswith("arena_")]
        for i in np.flatnonzero(m.geom_contype == 2):
            labels[i, arena] = i + 1
        labels[m.geom("body").id, m.geom("mat").id] = -1
        return labels + labels.T

    def contacts(self):
        pairs = self.d.contact.geom
        codes = self.labels[pairs[:, 0], pairs[:, 1]]
        for i in np.flatnonzero(codes):
            mujoco.mj_contactForce(self.m, self.d, i, self.force)
            if self.force[0] > 0.:
                if codes[i] < 0:
                    self.belly[self.tick] = True
                elif not self.touch[self.tick]:
                    self.touch[self.tick] = codes[i]
                    if not self.obstacle:
                        a, b = pairs[i]
                        other = b if a == codes[i] - 1 else a
                        self.obstacle = self.m.geom(other).name.removeprefix("arena_")

    def echo(self):
        # mj_step leaves the site transforms at the beginning of its last substep.
        mujoco.mj_forward(self.m, self.d)
        origin = self.d.site_xpos[self.sonar]
        axis = self.d.site_xmat[self.sonar].reshape(3, 3)[:, 2]
        return ray_echo(self.m, self.d, origin, axis, self.groups, self.hit)

    def advance(self, target):
        self.d.ctrl[:] += np.clip((target - self.d.ctrl) * self.lag, -self.limit, self.limit)
        mujoco.mj_step(self.m, self.d)
        self.contacts()
        self.tick += 1
        if self.tick % self.steps == 0:
            self.frames.append(self.d.qpos.copy())

    def walk(self, command):
        """One gait tick, returning only the integrated gyro reading, not true heading."""
        k = self.tick // self.steps
        d = self.d
        phase = math.tau * walker.CLOCK_HZ * k / HZ
        read = (pulses(d.qpos[7:25]) - B) / K
        self.angles[k % 2::2] = read[k % 2::2]
        acc = d.sensordata[self.acc:self.acc + 3] / 9.81 + self.shaking[k]
        self.gravity = brains.smoothed_gravity(self.gravity, acc)
        spin = d.sensordata[self.gyro:self.gyro + 3].copy()
        spin[0] = walker.ROLL_STEP * np.round(spin[0] / walker.ROLL_STEP)
        x = np.r_[math.sin(phase), math.cos(phase), self.angles - self.stand, self.gravity, spin / 5, command]
        self.actuate(self.motor_target(self.stand + gait()(x)))
        return spin[2] / HZ

    def motor_target(self, angles):
        return pulses(np.clip(angles, self.bounds[:, 0], self.bounds[:, 1]))

    def actuate(self, target_pulses):
        demand = (target_pulses - B) / K
        for j in range(self.steps):
            self.advance(self.previous if j < self.delay else demand)
        self.previous = demand

    def settle(self):
        times = np.arange(round(SETTLE / self.dt)) * self.dt + settle_trial.PERIOD
        targets = settle_trial.demands([(0., None, pulses(self.previous))], times, True)
        for k, target in enumerate(targets):
            if k == round(settle_trial.RELEASE / self.dt):
                self.m.actuator_gainprm[:, 0] = self.m.actuator_biasprm[:, 1] = 0.
            self.advance(target)
        return self.belly[self.tick - round(.5 / self.dt):self.tick].mean()
