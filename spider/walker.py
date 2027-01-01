"""
The walking task: an evolved network drives the model the way the real robot can be driven.

The brain sees only what the real SpiderPi Pro can sense: the angles of its 18 servos (the bus servos report them),
the IMU (gravity in the body frame and the gyro) and the phase of a clock (sin, cos), and the commands (to turn, to go
forward and sideways).
It does not see foot contacts.
Every control period it sets the target angles of the servos, as offsets from the default stand.

The servos are modelled beyond the position actuators of MuJoCo: a command arrives after a delay, and the target
follows it with a first-order lag (as the real servos do), no faster than the servo can turn. Every episode the physics is randomised (masses, friction, servo strength
and speed, damping, delay, sensor noise), so that what evolves does not depend on the details the model gets wrong.

The senses are as the robot's (sensing): each period only half the servos are read, in turn; gravity comes from the
accelerometer, which also feels the body shaking (the real one shakes more than the model, so a random vibration is
added), smoothed as on the robot; the gyro's roll rate comes in steps of 15.6 degrees a second.
"""
import math

import mujoco
import numpy as np

from spider.brains import BRAINS, COMMAND, COMMANDS, INPUTS, smoothed_gravity
from spider.model import (JOINT_RANGES, LEGS, SERVO_DELAY, SERVO_SPEED, SERVO_TAU, TERRAIN_CELLS, TERRAIN_MAX, TERRAIN_SIZE, build_xml,
                          stand_pose)

CONTROL_HZ = 25
CLOCK_HZ = 1.5
# Walking faster earns nothing: the first gait sped up to 0.5 m/s by hopping and skidding, which no real servo can.
TARGET_SPEED = 0.2
# The turning and omni tasks: the episode falls into SEGMENTS parts, each with its own commands. A turn command of 1
# asks for TURN_RATE (rad/s) to the left, forward 1 for TARGET_SPEED and sideways 1 for SIDE_SPEED (m/s) to the left.
SEGMENTS = 3
TURN_RATE = 0.5
SIDE_SPEED = 0.1
# The real gyro's roll rate comes only in these steps (rad/s): the board loses the low byte.
ROLL_STEP = math.radians(15.6)


def commands(seed, task="turn"):
    """
    The commands (turn, forward, sideways) of each segment of a seed's episode: SEGMENTS x COMMANDS. Walking, forward;
    in the turning task, forward while turning left, going straight and turning right in some order; in the omni task,
    anything between -1 and 1, the speed of the move (forward and sideways) at most 1.
    """
    c = np.zeros((SEGMENTS, COMMANDS))
    c[:, 1] = 1.0
    if task == "turn":
        c[:, 0] = np.random.default_rng([seed, 2]).permutation([-1.0, 0.0, 1.0])
    elif task == "omni":
        c = np.random.default_rng([seed, 3]).uniform(-1, 1, (SEGMENTS, COMMANDS))
        c[:, 1:] /= np.maximum(1.0, np.hypot(c[:, 1], c[:, 2]))[:, None]
    return c


def sensing(seed, steps, randomise=True):
    """
    The accelerometer's error in each control step of a seed's episode (g, body frame): a vibration the model's body
    does not have (white, its strength drawn per episode; standing still the real one is 50 times quieter) and a
    small offset (the board not quite level). From a stream of its own, so that the other draws stay as they were.
    """
    rng = np.random.default_rng([seed, 4])
    strength, offset, white = rng.uniform(0.05, 0.2), rng.normal(0, 0.02, 3), rng.normal(0, 1, (steps, 3))
    if not randomise:
        strength, offset = 0.12, np.zeros(3)
    return offset + strength * white


def segments(steps):
    """The segment of each control step."""
    return np.minimum(np.arange(steps) * SEGMENTS // steps, SEGMENTS - 1)


def heading(rotation):
    return math.atan2(rotation[1, 0], rotation[0, 0])


def turning_fitness(forward, sideways, turned, steps, seed):
    """
    The turning task's part of the fitness, from what the body did in each segment: metres forward along its heading
    (up to TARGET_SPEED), minus drift sideways and how far (rad) it turned from the turn the command asked for.
    """
    seconds = np.bincount(segments(steps), minlength=SEGMENTS) / CONTROL_HZ
    asked = commands(seed)[:, 0] * TURN_RATE * seconds
    return (np.minimum(forward, TARGET_SPEED * seconds) - 0.5 * np.abs(sideways) - np.abs(turned - asked)).sum()


def omni_fitness(forward, sideways, turned, steps, seed):
    """
    The omni task's part of the fitness, from what the body did in each segment (along its heading): how far it went
    the way asked, that is the distance asked minus how far it ended up from where it was asked to (so standing still
    scores 0), and minus how far (rad) it turned from the turn asked.
    """
    seconds = np.bincount(segments(steps), minlength=SEGMENTS) / CONTROL_HZ
    c = commands(seed, "omni")
    ahead, aside, turn = c[:, 1] * TARGET_SPEED * seconds, c[:, 2] * SIDE_SPEED * seconds, c[:, 0] * TURN_RATE * seconds
    return (np.hypot(ahead, aside) - np.hypot(forward - ahead, sideways - aside) - np.abs(turned - turn)).sum()


class Walker:
    def __init__(self, rough=False, world=""):
        self.rough = rough
        self.model = mujoco.MjModel.from_xml_string(build_xml(rough, world=world))
        self.data = mujoco.MjData(self.model)
        self.stand = np.array(stand_pose()).ravel()
        lows = [math.radians(JOINT_RANGES[p][0]) for _ in range(6) for p in ("coxa", "femur", "tibia")]
        highs = [math.radians(JOINT_RANGES[p][1]) for _ in range(6) for p in ("coxa", "femur", "tibia")]
        self.low, self.high = np.array(lows), np.array(highs)
        m = self.model
        self.nominal = {
            "body_mass": m.body_mass.copy(),
            "body_inertia": m.body_inertia.copy(),
            "geom_friction": m.geom_friction.copy(),
            "actuator_gainprm": m.actuator_gainprm.copy(),
            "actuator_biasprm": m.actuator_biasprm.copy(),
            "actuator_forcerange": m.actuator_forcerange.copy(),
            "dof_damping": m.dof_damping.copy(),
        }
        self.body = m.body("body").id
        self.feet = {m.geom(name).id for name in (f"{leg}_foot" for leg in self.leg_names())}
        self.foot_order = [m.geom(f"{leg}_foot").id for leg in self.leg_names()]
        self.feet_down = set()
        self.gyro = m.sensor("gyro").adr[0]
        self.accelerometer = m.sensor("accelerometer").adr[0]
        self.substeps = round(1 / CONTROL_HZ / m.opt.timestep)

    @staticmethod
    def leg_names():
        return [name for name, _, _ in LEGS]

    def ground_contacts(self):
        """
        The feet on the ground, how fast they slide (m/s, summed) and whether any other part touches the ground. Keeps
        which feet are down in feet_down.
        """
        m, d = self.model, self.data
        feet = {}
        other = False
        for i in range(d.ncon):
            c = d.contact[i]
            if m.geom_bodyid[c.geom1] != 0 and m.geom_bodyid[c.geom2] != 0:
                continue
            g = c.geom2 if m.geom_bodyid[c.geom1] == 0 else c.geom1
            if g in self.feet:
                feet[g] = c.pos
            else:
                other = True
        slip = 0.0
        v = np.zeros(6)
        for g, point in feet.items():
            # The velocity of the foot at the contact point: a foot that rolls over the ground does not slide.
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
            u = v[3:] + np.cross(v[:3], point - d.geom_xpos[g])
            slip += math.hypot(u[0], u[1])
        self.feet_down = set(feet)
        return len(feet), slip, other

    def hold(self, height, strength):
        """Pushes the body towards the height and level with springs, carrying its weight at 2 cm below the height."""
        m, d = self.model, self.data
        weight = -m.opt.gravity[2] * m.body_subtreemass[self.body]
        rotation = d.xmat[self.body].reshape(3, 3)
        up = rotation[:, 2]
        spin = rotation @ d.qvel[3:6]
        lift = weight / 0.02 * (height - d.qpos[2]) - weight / 0.2 * d.qvel[2]
        d.xfrc_applied[self.body, :3] = (0.0, 0.0, strength * max(0.0, lift))
        d.xfrc_applied[self.body, 3:] = strength * (5.0 * np.array([up[1], -up[0], 0.0]) - 0.2 * spin)

    def terrain(self, rng, height):
        """
        Lays random rough ground up to the height (m): smooth bumps about 10 cm across, with a flat patch where the
        robot starts. With height 0, flat ground.
        """
        nx, ny = TERRAIN_CELLS
        coarse = rng.uniform(0, 1, (ny // 5 + 2, nx // 5 + 2))
        xs, ys = np.linspace(0, coarse.shape[1] - 1, nx), np.linspace(0, coarse.shape[0] - 1, ny)
        rows = np.array([np.interp(xs, np.arange(coarse.shape[1]), r) for r in coarse])
        field = np.array([np.interp(ys, np.arange(coarse.shape[0]), c) for c in rows.T]).T
        x, y = np.meshgrid(np.linspace(-TERRAIN_SIZE[0], TERRAIN_SIZE[0], nx),
                           np.linspace(-TERRAIN_SIZE[1], TERRAIN_SIZE[1], ny))
        flat = np.clip((np.hypot(x, y) - 0.2) / 0.2, 0, 1)
        self.model.hfield_data[:] = (height / TERRAIN_MAX * field * flat).ravel()

    def randomise(self, rng):
        """
        Sets up the physics of an episode; with rng None, the nominal one. Returns the servo speed, lag (time constant),
        delay and noise.
        """
        m = self.model
        for name, value in self.nominal.items():
            getattr(m, name)[:] = value
        if rng is None:
            return SERVO_SPEED, SERVO_TAU, self.delay(SERVO_DELAY), 0.0
        scale = rng.uniform(0.85, 1.15, m.nbody)
        m.body_mass[:] *= scale
        m.body_inertia[:] *= scale[:, None]
        m.geom_friction[:, 0] = rng.uniform(0.5, 1.2)
        kp = rng.uniform(0.7, 1.3) * self.nominal["actuator_gainprm"][:, 0]
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_forcerange[:] *= rng.uniform(0.8, 1.25)
        m.dof_damping[6:] *= rng.uniform(0.5, 2.0)
        return (SERVO_SPEED * rng.uniform(0.7, 1.2), SERVO_TAU * rng.uniform(0.7, 1.3),
                self.delay(SERVO_DELAY * rng.uniform(0.7, 1.3)), 0.01)

    def delay(self, seconds):
        """The dead time in substeps of a control period: a command takes effect at that substep."""
        return min(self.substeps - 1, round(seconds / self.model.opt.timestep))

    def episode(self, params, hidden, seed, seconds=10.0, randomise=True, on_step=None, strictness=1.0, kind="flat",
                assist=0.0, terrain=0.0, task="walk", smooth=0.0, steer=None, on_substep=None):
        """
        Fitness of a brain in one episode: metres forward (up to TARGET_SPEED), minus drift sideways, energy, a fall,
        and what a real robot could not get away with: metres the stance feet slide, seconds anything but the feet
        touches the ground, and seconds fewer than three feet stand on it. These penalties are scaled by strictness.

        With assist above 0 a hand holds the body up at the height of the stand and level, with that share of the
        strength needed to carry it (like a parent holding a child learning to walk).

        With terrain above 0 (needs a rough Walker) the ground is rough, the bumps up to a random height between a
        quarter of terrain and terrain (m).

        The task "turn" gives the brain a command, the rate to turn at, which changes between the segments of the
        episode (see commands); instead of metres forward and drift, the fitness counts them along the body's heading in
        each segment and how far the turn missed the command (turning_fitness). The task "omni" asks for any turn and
        move, forward or back and sideways (omni_fitness).

        smooth weighs a penalty for jerky commands: the squared second differences of the targets the brain sets, summed
        over the joints and the steps, per second. Real servos cannot follow what the model's can.

        steer, if given, gives the commands instead of the task: steer(data, step) returns them (turn, forward,
        sideways), as a higher brain would.
        """
        rng = np.random.default_rng(seed)
        speed, tau, delay, noise = self.randomise(rng if randomise else None)
        m, d = self.model, self.data
        brain = BRAINS[kind](params, hidden)
        if self.rough:
            # A separate stream, so that the physics of a seed stay the same as on flat ground.
            ground = np.random.default_rng([seed, 1])
            self.terrain(ground, terrain * ground.uniform(0.25, 1) if terrain else 0.0)
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.15
        d.qpos[7:] = self.stand
        d.ctrl[:] = self.stand
        mujoco.mj_forward(m, d)
        while d.time < 0.5:
            mujoco.mj_step(m, d)
        start = d.qpos[:2].copy()
        height = d.qpos[2]
        target = self.stand.copy()
        command = self.stand.copy()
        pending = []
        max_move = speed * m.opt.timestep
        lag = min(1.0, m.opt.timestep / tau) if tau else 1.0
        energy = 0.0
        slid = touched = unstable = jerk = 0.0
        last, before_last = self.stand.copy(), self.stand.copy()
        fell = False
        t0 = d.time
        steps = int(seconds * CONTROL_HZ)
        asked = commands(seed, task)
        part = segments(steps)
        forward, sideways, turned = np.zeros(SEGMENTS), np.zeros(SEGMENTS), np.zeros(SEGMENTS)
        shaking = sensing(seed, steps, randomise)
        angles = d.qpos[7:] - self.stand
        gravity = None
        for k in range(steps):
            t = d.time - t0
            up = d.xmat[self.body].reshape(3, 3)
            before, facing = d.qpos[:2].copy(), heading(up)
            x = np.empty(INPUTS + COMMANDS)
            x[COMMAND:] = asked[part[k]] if steer is None else steer(d, k)
            x[0] = math.sin(2 * math.pi * CLOCK_HZ * t)
            x[1] = math.cos(2 * math.pi * CLOCK_HZ * t)
            read = d.qpos[7:] - self.stand + rng.normal(0, noise, 18) if noise else d.qpos[7:] - self.stand
            angles[k % 2::2] = read[k % 2::2]
            x[2:20] = angles
            acceleration = d.sensordata[self.accelerometer:self.accelerometer + 3] / 9.81 + shaking[k]
            gravity = smoothed_gravity(gravity, acceleration)
            x[20:23] = gravity
            spin = d.sensordata[self.gyro:self.gyro + 3].copy()
            spin[0] = ROLL_STEP * np.round(spin[0] / ROLL_STEP)
            x[23:26] = spin / 5
            new = np.clip(self.stand + brain(x), self.low, self.high)
            jerk += np.square(new - 2 * last + before_last).sum() / CONTROL_HZ
            before_last, last = last, new
            pending.append(new)
            for s in range(self.substeps):
                if s == delay and pending:
                    command = pending.pop(0)
                target += np.clip((command - target) * lag, -max_move, max_move)
                d.ctrl[:] = target
                if assist:
                    self.hold(height, assist)
                if on_substep is not None:
                    qvel = d.qvel.copy()
                mujoco.mj_step(m, d)
                if on_substep is not None:
                    on_substep(d, qvel)
                energy += np.abs(d.actuator_force * d.qvel[6:]).sum() * m.opt.timestep
            step = d.qpos[:2] - before
            forward[part[k]] += step[0] * math.cos(facing) + step[1] * math.sin(facing)
            sideways[part[k]] += step[1] * math.cos(facing) - step[0] * math.sin(facing)
            turned[part[k]] += (heading(d.xmat[self.body].reshape(3, 3)) - facing + math.pi) % (2 * math.pi) - math.pi
            feet, slip, other = self.ground_contacts()
            slid += slip / CONTROL_HZ
            touched += other / CONTROL_HZ
            unstable += (feet < 3) / CONTROL_HZ
            if on_step is not None:
                on_step(d)
            if d.xmat[self.body][8] < 0.3 or d.qpos[2] < 0.04:
                fell = True
                break
        moved = d.qpos[:2] - start
        if task == "turn":
            task_fitness = turning_fitness(forward, sideways, turned, steps, seed)
        elif task == "omni":
            task_fitness = omni_fitness(forward, sideways, turned, steps, seed)
        else:
            task_fitness = min(moved[0], TARGET_SPEED * seconds) - 0.5 * abs(moved[1])
        return (task_fitness - 0.002 * energy - smooth * jerk - (1.0 if fell else 0.0)
                - strictness * (0.3 * slid + touched + 0.2 * unstable))


_walkers = {}


def evaluate(job):
    """
    For a process pool: (kind, params, hidden, seed, seconds, strictness, assist[, terrain[, task[, smooth]]]) ->
    fitness.
    """
    kind, params, hidden, seed, seconds, strictness, assist, *rest = job
    terrain = rest[0] if rest else 0.0
    task = rest[1] if len(rest) > 1 else "walk"
    smooth = rest[2] if len(rest) > 2 else 0.0
    rough = terrain > 0
    if rough not in _walkers:
        _walkers[rough] = Walker(rough)
    return _walkers[rough].episode(params, hidden, seed, seconds, strictness=strictness, kind=kind, assist=assist,
                                   terrain=terrain, task=task, smooth=smooth)
