"""
The walking task: an evolved network drives the model the way the real robot can be driven.

The brain sees only what the real SpiderPi Pro can sense: the angles of its 18 servos (the bus servos report them),
the IMU (gravity in the body frame and the gyro) and the phase of a clock (sin, cos). It does not see foot contacts.
Every control period it sets the target angles of the servos, as offsets from the default stand.

The servos are modelled beyond the position actuators of MuJoCo: a command arrives after a delay, and the target moves
towards it no faster than the servo can turn. Every episode the physics is randomised (masses, friction, servo strength
and speed, damping, delay, sensor noise), so that what evolves does not depend on the details the model gets wrong.
"""
import math

import mujoco
import numpy as np

from spider.model import JOINT_RANGES, LEGS, SERVO_SPEED, build_xml, stand_pose

CONTROL_HZ = 25
CLOCK_HZ = 1.5
# Walking faster earns nothing: the first gait sped up to 0.5 m/s by hopping and skidding, which no real servo can.
TARGET_SPEED = 0.2
MAX_OFFSET = 0.7
INPUTS = 2 + 18 + 3 + 3
OUTPUTS = 18


def parameter_count(hidden):
    return (INPUTS + 1) * hidden + (hidden + 1) * OUTPUTS


class Brain:
    """One hidden layer of tanh units; the outputs are the offsets of the servo targets from the stand, in radians."""

    def __init__(self, params, hidden):
        k = (INPUTS + 1) * hidden
        self.w1 = params[:k].reshape(hidden, INPUTS + 1)
        self.w2 = params[k:].reshape(OUTPUTS, hidden + 1)

    def __call__(self, x):
        h = np.tanh(self.w1[:, 0] + self.w1[:, 1:] @ x)
        return MAX_OFFSET * np.tanh(self.w2[:, 0] + self.w2[:, 1:] @ h)


class Walker:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(build_xml())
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
        self.gyro = m.sensor("gyro").adr[0]
        self.substeps = round(1 / CONTROL_HZ / m.opt.timestep)

    @staticmethod
    def leg_names():
        return [name for name, _, _ in LEGS]

    def ground_contacts(self):
        """The feet on the ground, how fast they slide (m/s, summed) and whether any other part touches the ground."""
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
        return len(feet), slip, other

    def randomise(self, rng):
        """Sets up the physics of an episode; with rng None, the nominal one. Returns the servo speed, delay and noise."""
        m = self.model
        for name, value in self.nominal.items():
            getattr(m, name)[:] = value
        if rng is None:
            return SERVO_SPEED, self.substeps // 2, 0.0
        scale = rng.uniform(0.85, 1.15, m.nbody)
        m.body_mass[:] *= scale
        m.body_inertia[:] *= scale[:, None]
        m.geom_friction[:, 0] = rng.uniform(0.5, 1.2)
        kp = rng.uniform(0.7, 1.3) * self.nominal["actuator_gainprm"][:, 0]
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_forcerange[:] *= rng.uniform(0.75, 1.1)
        m.dof_damping[6:] *= rng.uniform(0.5, 2.0)
        return SERVO_SPEED * rng.uniform(0.7, 1.2), int(rng.integers(0, self.substeps)), 0.01

    def episode(self, params, hidden, seed, seconds=10.0, randomise=True, on_step=None, strictness=1.0):
        """
        Fitness of a brain in one episode: metres forward (up to TARGET_SPEED), minus drift sideways, energy, a fall,
        and what a real robot could not get away with: metres the stance feet slide, seconds anything but the feet
        touches the ground, and seconds fewer than three feet stand on it. These penalties are scaled by strictness.
        """
        rng = np.random.default_rng(seed)
        speed, delay, noise = self.randomise(rng if randomise else None)
        m, d = self.model, self.data
        brain = Brain(params, hidden)
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.15
        d.qpos[7:] = self.stand
        d.ctrl[:] = self.stand
        mujoco.mj_forward(m, d)
        while d.time < 0.5:
            mujoco.mj_step(m, d)
        start = d.qpos[:2].copy()
        target = self.stand.copy()
        command = self.stand.copy()
        pending = []
        max_move = speed * m.opt.timestep
        energy = 0.0
        slid = touched = unstable = 0.0
        fell = False
        t0 = d.time
        steps = int(seconds * CONTROL_HZ)
        for k in range(steps):
            t = d.time - t0
            up = d.xmat[self.body].reshape(3, 3)
            x = np.empty(INPUTS)
            x[0] = math.sin(2 * math.pi * CLOCK_HZ * t)
            x[1] = math.cos(2 * math.pi * CLOCK_HZ * t)
            x[2:20] = d.qpos[7:] - self.stand + rng.normal(0, noise, 18) if noise else d.qpos[7:] - self.stand
            x[20:23] = -up[2, :]
            x[23:26] = d.sensordata[self.gyro:self.gyro + 3] / 5
            pending.append(np.clip(self.stand + brain(x), self.low, self.high))
            for s in range(self.substeps):
                if s == delay and pending:
                    command = pending.pop(0)
                target += np.clip(command - target, -max_move, max_move)
                d.ctrl[:] = target
                mujoco.mj_step(m, d)
                energy += np.abs(d.actuator_force * d.qvel[6:]).sum() * m.opt.timestep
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
        return (min(moved[0], TARGET_SPEED * seconds) - 0.5 * abs(moved[1]) - 0.002 * energy - (1.0 if fell else 0.0)
                - strictness * (0.3 * slid + touched + 0.2 * unstable))


_walker = None


def evaluate(job):
    """For a process pool: (params, hidden, seed, seconds, strictness) -> fitness."""
    global _walker
    if _walker is None:
        _walker = Walker()
    params, hidden, seed, seconds, strictness = job
    return _walker.episode(params, hidden, seed, seconds, strictness=strictness)
