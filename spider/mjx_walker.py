"""
The walking task of walker.py on the GPU with MuJoCo MJX on Warp (needs an NVIDIA driver with CUDA 13): thousands of
episodes at once instead of one per CPU core.

The episodes are the same as walker.Walker.episode, to the random numbers: the physics, the ground and the sensor noise
of every seed are drawn on the CPU by Walker itself and sent to the GPU, which walks them in single precision. The
brains are written again in JAX (BRAINS here, the same parameters as spider.brains).

Every episode is a world of Warp; all candidates of a generation walk the same seeds, and world i is seed i % seeds, so
the randomised physics is stored once per seed. Warp has one height field and one list of contacts for all worlds: the
rough ground of each seed is a tile of a large height field, and the contacts with the ground are read from contact
sensors of the model.
"""
import functools
import math

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from spider.brains import COMMAND, GRAVITY_SMOOTHING, INPUTS, MAX_OFFSET, ModularBrain
from spider.model import TERRAIN_CELLS, TERRAIN_SIZE, build_xml
from spider.walker import (CLOCK_HZ, CONTROL_HZ, ROLL_STEP, SEGMENTS, SIDE_SPEED, TARGET_SPEED, TURN_RATE, Walker,
                           commands, segments, sensing)

RANDOMISED = ("body_mass", "body_inertia", "geom_friction", "actuator_gainprm", "actuator_biasprm",
              "actuator_forcerange", "dof_damping")


def _flat(hidden):
    def init(p):
        return ()

    def step(p, state, x):
        k = (INPUTS + 1) * hidden
        w1 = p[:k].reshape(hidden, INPUTS + 1)
        w2 = p[k:].reshape(18, hidden + 1)
        h = jnp.tanh(w1[:, 0] + w1[:, 1:] @ x[:INPUTS])
        return state, MAX_OFFSET * jnp.tanh(w2[:, 0] + w2[:, 1:] @ h)

    return init, step


SIDE = np.array(ModularBrain.SIDE, dtype=float)
MIRROR = np.stack([SIDE, np.ones(6), np.ones(6)], axis=1)
POSITION = np.array(ModularBrain.POSITION)
_HAS = {name: np.array([j is not None for j in getattr(ModularBrain, name)]) for name in ("FRONT", "BACK")}
_INDEX = {name: np.array([0 if j is None else j for j in getattr(ModularBrain, name)]) for name in ("FRONT", "BACK")}
OPPOSITE = np.array(ModularBrain.OPPOSITE)


def _modules(p, hidden, outputs, x, clock, heard=0):
    """
    ModularBrain._outputs: the outputs of the six modules (6 x outputs), each getting its row of clock and hearing the
    first heard commands, mirrored (SteerBrain one, OmniBrain three).
    """
    inputs = ModularBrain.MODULE_INPUTS + heard
    k = (inputs + 1) * hidden
    w1 = p[:k].reshape(hidden, inputs + 1)
    w2 = p[k:k + (hidden + 1) * outputs].reshape(outputs, hidden + 1)
    legs = x[2:20].reshape(6, 3) * MIRROR
    gravity, gyro = x[20:23], x[23:26]
    left = SIDE[:, None]
    m = jnp.concatenate([
        clock,
        legs,
        gravity[None, :] * jnp.concatenate([jnp.ones((6, 1)), left, jnp.ones((6, 1))], axis=1),
        gyro[None, :] * jnp.concatenate([left, jnp.ones((6, 1)), left], axis=1),
        POSITION[:, None],
        legs[_INDEX["FRONT"], :2] * _HAS["FRONT"][:, None],
        legs[_INDEX["BACK"], :2] * _HAS["BACK"][:, None],
        legs[OPPOSITE, 1:2],
    ] + [x[COMMAND + i] * (np.ones(6) if i == 1 else SIDE)[:, None] for i in range(heard)], axis=1)
    h = jnp.tanh(m @ w1[:, 1:].T + w1[:, 0])
    return MAX_OFFSET * jnp.tanh(h @ w2[:, 1:].T + w2[:, 0])


def _modular(hidden, heard=0):
    def init(p):
        return ()

    def step(p, state, x):
        phase = math.pi * p[-6:]
        cos, sin = jnp.cos(phase), jnp.sin(phase)
        clock = jnp.stack((x[0] * cos + x[1] * sin, x[1] * cos - x[0] * sin), axis=1)
        return state, (_modules(p, hidden, 3, x, clock, heard) * MIRROR).ravel()

    return init, step


def _cpg(hidden):
    def init(p):
        return 0.01 * jnp.arange(6.0)

    def step(p, oscillator, x):
        rate, coupling, side_bias, opposite_bias, feedback = (p[-5 + i] for i in range(5))
        omega = 2 * math.pi * 1.5 * jnp.exp(jnp.clip(rate, -2, 2))
        out = _modules(p, hidden, 4, x, jnp.stack((jnp.sin(oscillator), jnp.cos(oscillator)), axis=1))
        drive = omega + 2 * math.pi * feedback * out[:, 3] / MAX_OFFSET
        for index, has, bias in ((_INDEX["FRONT"], _HAS["FRONT"], -math.pi * side_bias),
                                 (_INDEX["BACK"], _HAS["BACK"], math.pi * side_bias),
                                 (OPPOSITE, np.ones(6, bool), math.pi * opposite_bias)):
            drive += has * 2 * math.pi * coupling * jnp.sin(oscillator[index] - oscillator - bias)
        return oscillator + drive / 25, (out[:, :3] * MIRROR).ravel()

    return init, step


def _reflex(hidden):
    def init(p):
        return jnp.zeros((6, 2))

    def step(p, memory, x):
        out = _modules(p, hidden, 5, x, memory)
        return out[:, 3:] / MAX_OFFSET, (out[:, :3] * MIRROR).ravel()

    return init, step


BRAINS = {"flat": _flat, "modular": _modular, "cpg": _cpg, "reflex": _reflex,
          "steer": functools.partial(_modular, heard=1), "omni": functools.partial(_modular, heard=3)}


class GpuWalker:
    """Walks batches of episodes; one per kind of ground (flat or rough), like walker.Walker."""

    def __init__(self, rough=False):
        self.rough = rough
        self.walker = Walker(rough)
        m = self.walker.model
        self.settle = int(round(0.5 / m.opt.timestep))
        self.body = self.walker.body
        self.feet = np.array(self.walker.foot_order)
        self.tibia = np.array(m.geom_bodyid[self.feet])
        self.foot_sensors = np.array([m.sensor(f"{leg}_ground").adr[0] for leg in self.walker.leg_names()])
        self.ground_sensor = int(m.sensor("ground").adr[0])
        self.models = {}
        self.compiled = {}

    def tiles(self, seeds):
        """The columns and rows of the tiles of ground, one per seed (on flat ground one, shared)."""
        if not self.rough:
            return 1, 1
        columns = math.ceil(math.sqrt(len(seeds)))
        return columns, math.ceil(len(seeds) / columns)

    def model(self, tiles):
        if tiles not in self.models:
            m = mujoco.MjModel.from_xml_string(build_xml(self.rough, tiles))
            d = mujoco.MjData(m)
            d.qpos[2] = 0.15
            d.qpos[7:] = self.walker.stand
            d.ctrl[:] = self.walker.stand
            mujoco.mj_forward(m, d)
            self.models[tiles] = m, d, mjx.put_model(m, impl="warp")
        return self.models[tiles]

    def setup(self, seeds, seconds, terrain, randomise=True, task="walk"):
        """
        The physics, ground and sensor noise of each seed, drawn as walker.Walker.episode draws them. On rough ground
        the ground of each seed is a tile of one large height field (Warp has one for all episodes), and the robot
        starts in the middle of its tile.
        """
        w, m = self.walker, self.walker.model
        steps = int(seconds * CONTROL_HZ)
        columns, rows = self.tiles(seeds)
        nx, ny = TERRAIN_CELLS
        field = np.zeros((rows * ny, columns * nx))
        spacing = 2 * TERRAIN_SIZE[0] / (nx - 1)
        out = {name: [] for name in RANDOMISED + ("speed", "tau", "delay", "noise", "shaking", "start", "commands")}
        for k, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            speed, tau, delay, noise = w.randomise(rng if randomise else None)
            for name in RANDOMISED:
                out[name].append(getattr(m, name).copy())
            out["speed"].append(speed)
            out["tau"].append(tau)
            out["delay"].append(delay)
            out["noise"].append(rng.normal(0, noise, (steps, 18)) if noise else np.zeros((steps, 18)))
            out["commands"].append(commands(seed, task))
            out["shaking"].append(sensing(seed, steps, randomise))
            column, row = k % columns, k // columns
            out["start"].append([spacing * (column * nx - (columns * nx - nx) / 2),
                                 spacing * (row * ny - (rows * ny - ny) / 2)])
            if self.rough:
                ground = np.random.default_rng([seed, 1])
                w.terrain(ground, terrain * ground.uniform(0.25, 1) if terrain else 0.0)
                field[row * ny:(row + 1) * ny, column * nx:(column + 1) * nx] = m.hfield_data.reshape(ny, nx)
        w.randomise(None)
        s = {name: jnp.asarray(np.array(value), dtype=jnp.int32 if name == "delay" else jnp.float32)
             for name, value in out.items()}
        if self.rough:
            s["hfield_data"] = jnp.asarray(field.ravel(), jnp.float32)
        return s

    def _episodes(self, kind, hidden, steps, tiles, seeds, candidates, task="walk"):
        """A function of (setup, candidates, strictness, assist, smooth) -> fitness (candidates x seeds)."""
        init_brain, step_brain = BRAINS[kind](hidden)
        m, d0, mx0 = self.model(tiles)
        w = self.walker
        stand = jnp.asarray(w.stand, dtype=jnp.float32)
        low, high = jnp.asarray(w.low, jnp.float32), jnp.asarray(w.high, jnp.float32)
        body, tibia = self.body, jnp.asarray(self.tibia)
        accelerometer = int(w.accelerometer)
        odd = jnp.arange(18) % 2
        foot_sensors, ground_sensor = jnp.asarray(self.foot_sensors), self.ground_sensor
        dt = float(m.opt.timestep)
        substeps, settle = w.substeps, self.settle
        weight = float(-m.opt.gravity[2] * m.body_subtreemass[body])
        worlds = seeds * candidates
        part = jnp.asarray(segments(steps))
        seconds = jnp.asarray(np.bincount(segments(steps), minlength=SEGMENTS) / CONTROL_HZ, jnp.float32)

        def heading(rotation):
            return jnp.arctan2(rotation[1, 0], rotation[0, 0])

        def hold(d, height, strength):
            rotation = d.xmat[body]
            up = rotation[:, 2]
            spin = rotation @ d.qvel[3:6]
            lift = weight / 0.02 * (height - d.qpos[2]) - weight / 0.2 * d.qvel[2]
            force = jnp.concatenate([jnp.array([0.0, 0.0]), strength * jnp.maximum(0.0, lift)[None],
                                     strength * (5.0 * jnp.stack([up[1], -up[0], 0.0]) - 0.2 * spin)])
            return d.replace(xfrc_applied=d.xfrc_applied.at[body].set(force))

        def ground_contacts(d):
            found = d.sensordata[foot_sensors]
            down = found > 0
            point = d.sensordata[foot_sensors[:, None] + jnp.arange(1, 4)]
            # The velocity of the foot at the contact point (mj_objectVelocity), from the com-based velocity.
            spin, velocity = d.cvel[tibia, :3], d.cvel[tibia, 3:]
            u = velocity + jnp.cross(spin, point - d.subtree_com[body])
            slip = jnp.where(down, jnp.hypot(u[:, 0], u[:, 1]), 0.0).sum()
            return down.sum(), slip, d.sensordata[ground_sensor] > found.sum()

        def episode(mx, s, world, candidates, strictness, assist, smooth):
            seed, params = world % seeds, candidates[world // seeds]
            d = mjx.put_data(m, d0, impl="warp", naconmax=worlds * 48, njmax=256, dummy_arg_for_batching=world)
            d = d.replace(qpos=d.qpos.at[:2].add(s["start"][seed]))
            d = jax.lax.fori_loop(0, settle, lambda _, d: mjx.step(mx, d), d)
            start = d.qpos[:2]
            height = d.qpos[2]
            t0 = d.time
            max_move = s["speed"][seed] * dt
            lag = jnp.minimum(1.0, dt / s["tau"][seed])
            delay, noise, shaking = s["delay"][seed], s["noise"][seed], s["shaking"][seed]

            def control(carry, k):
                (d, target, command, brain, energy, slid, touched, unstable, alive, end, track, jerk, last,
                 before_last, angles, gravity) = carry
                t = d.time - t0
                up = d.xmat[body]
                before, facing = d.qpos[:2], heading(up)
                # walker.Walker.episode: half the servos read, the accelerometer's gravity smoothed, the roll rate in steps.
                angles = jnp.where(odd == k % 2, d.qpos[7:] - stand + noise[k], angles)
                acceleration = d.sensordata[accelerometer:accelerometer + 3] / 9.81 + shaking[k]
                sample = -acceleration / jnp.linalg.norm(acceleration)
                gravity = jnp.where(k == 0, sample, gravity + GRAVITY_SMOOTHING * (sample - gravity))
                spin = d.qvel[3:6].at[0].set(ROLL_STEP * jnp.round(d.qvel[3] / ROLL_STEP))
                x = jnp.concatenate([
                    jnp.stack([jnp.sin(2 * math.pi * CLOCK_HZ * t), jnp.cos(2 * math.pi * CLOCK_HZ * t)]),
                    angles,
                    gravity,
                    spin / 5,
                    s["commands"][seed][part[k]],
                ])
                brain, out = step_brain(params, brain, x)
                new = jnp.clip(stand + out, low, high)
                jerk = jerk + jnp.where(alive, jnp.square(new - 2 * last + before_last).sum() / CONTROL_HZ, 0.0)

                def substep(inner, i):
                    d, target, command, energy = inner
                    command = jnp.where(i == delay, new, command)
                    target = target + jnp.clip((command - target) * lag, -max_move, max_move)
                    d = hold(d.replace(ctrl=target), height, assist)
                    d = mjx.step(mx, d)
                    energy = energy + jnp.abs(d.actuator_force * d.qvel[6:]).sum() * dt
                    return (d, target, command, energy), None

                (d, target, command, step_energy), _ = jax.lax.scan(
                    substep, (d, target, command, jnp.float32(0)), jnp.arange(substeps))
                feet_down, slip, other = ground_contacts(d)
                energy = energy + jnp.where(alive, step_energy, 0.0)
                slid = slid + jnp.where(alive, slip / CONTROL_HZ, 0.0)
                touched = touched + jnp.where(alive, other / CONTROL_HZ, 0.0)
                unstable = unstable + jnp.where(alive, (feet_down < 3) / CONTROL_HZ, 0.0)
                end = jnp.where(alive, d.qpos[:2], end)
                step = d.qpos[:2] - before
                cos, sin = jnp.cos(facing), jnp.sin(facing)
                turn = (heading(d.xmat[body]) - facing + math.pi) % (2 * math.pi) - math.pi
                moved = jnp.stack([step[0] * cos + step[1] * sin, step[1] * cos - step[0] * sin, turn])
                track = track + jnp.where(alive, moved[:, None] * (jnp.arange(SEGMENTS) == part[k]), 0.0)
                fell = (d.xmat[body][2, 2] < 0.3) | (d.qpos[2] < 0.04)
                alive = alive & ~fell
                return (d, target, command, brain, energy, slid, touched, unstable, alive, end, track, jerk, new,
                        last, angles, gravity), None

            zero = jnp.float32(0)
            carry = (d, stand, stand, init_brain(params), zero, zero, zero, zero, jnp.array(True), start,
                     jnp.zeros((3, SEGMENTS), jnp.float32), zero, stand, stand, d.qpos[7:] - stand,
                     jnp.array([0.0, 0.0, -1.0], jnp.float32))
            carry, _ = jax.lax.scan(control, carry, jnp.arange(steps))
            _, _, _, _, energy, slid, touched, unstable, alive, end, track, jerk, _, _, _, _ = carry
            if task == "turn":
                # walker.turning_fitness
                forward, sideways, turned = track
                asked = s["commands"][seed][:, 0] * TURN_RATE * seconds
                task_fitness = (jnp.minimum(forward, TARGET_SPEED * seconds) - 0.5 * jnp.abs(sideways)
                                - jnp.abs(turned - asked)).sum()
            elif task == "omni":
                # walker.omni_fitness
                forward, sideways, turned = track
                c = s["commands"][seed]
                ahead, aside = c[:, 1] * TARGET_SPEED * seconds, c[:, 2] * SIDE_SPEED * seconds
                task_fitness = (jnp.hypot(ahead, aside) - jnp.hypot(forward - ahead, sideways - aside)
                                - jnp.abs(turned - c[:, 0] * TURN_RATE * seconds)).sum()
            else:
                moved = end - start
                task_fitness = jnp.minimum(moved[0], TARGET_SPEED * steps / CONTROL_HZ) - 0.5 * jnp.abs(moved[1])
            return (task_fitness - 0.002 * energy - smooth * jerk - jnp.where(alive, 0.0, 1.0)
                    - strictness * (0.3 * slid + touched + 0.2 * unstable))

        def run(s, candidates, strictness, assist, smooth):
            # The randomised physics per seed: Warp takes world i's from row i % seeds.
            mx = mx0.tree_replace({name: s[name] for name in RANDOMISED + (("hfield_data",) if "hfield_data" in s else ())})
            fitness = jax.vmap(episode, in_axes=(None, None, 0, None, None, None, None))(
                mx, s, jnp.arange(worlds), candidates, strictness, assist, smooth)
            return fitness.reshape(candidates.shape[0], seeds)

        return jax.jit(run)

    def evaluate(self, kind, hidden, candidates, seeds, seconds=10.0, strictness=1.0, assist=0.0, terrain=0.0,
                 randomise=True, task="walk", smooth=0.0):
        """Fitness of each candidate (rows of candidates) in each seed's episode: candidates x seeds."""
        steps = int(seconds * CONTROL_HZ)
        candidates = np.asarray(candidates)
        tiles = self.tiles(seeds)
        key = (kind, hidden, steps, tiles, len(seeds), len(candidates), task)
        if key not in self.compiled:
            self.compiled[key] = self._episodes(kind, hidden, steps, tiles, len(seeds), len(candidates), task)
        s = self.setup(seeds, seconds, terrain, randomise, task)
        scores = self.compiled[key](s, jnp.asarray(candidates, jnp.float32), jnp.float32(strictness),
                                    jnp.float32(assist), jnp.float32(smooth))
        return np.asarray(scores)


@functools.cache
def gpu_walker(rough):
    return GpuWalker(rough)
