"""
A flat world for the higher brain: the robot is a disc that moves as the walking brain (omni3) does the commands, in a
walled arena with round obstacles, sensing only the ultrasonic range ahead. The higher brain, a tiny recurrent network
from the range to the commands (turn, forward, sideways), is evolved here with separable CMA-ES, as the walking brains
are in spider/evolve.py; a generation of thousands of discs takes a fraction of a second on the CPU, so no GPU or MuJoCo.

The drive is to wander without bumping into things: the fitness is the floor area visited (cells of CELL metres) minus
COLLISION square metres for every second in contact with a wall or an obstacle. The distance walked would be cheated by
circling in the open.

The disc's speeds for commands of 1 are omni3's on the real robot (wiki, Robot sessions, session 0): against MuJoCo
(0.195, 0.168, 0.088 m/s and 29 degrees a second) replaying the same walks, 22 % faster forward, 14 % back, 10 %
turning and the same sideways (the overhead camera's distances divided by 1.08 for the body's height). Every episode
scales them by its own errors and adds a drift (the robot's, measured treading in place, always: the gait never stops), and the robot reaches a new command with a lag. The walking brain was evolved with
commands held for seconds, so the higher brain decides every DECIDE seconds.

    python -m spider.world2d evolve --run runs/world2d-wander1
    python -m spider.world2d show runs/world2d-wander1/champion.npz world.svg
    python -m spider.world2d gif runs/world2d-wander1/champion.npz world.gif
"""
import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np

from spider.seeds import TRAIN_END
from spider import provenance

DT = 0.1
SECONDS = 60.0
DECIDE = 1.0
RADIUS = 0.28
FORWARD, BACK, SIDE, TURN = 0.235, 0.19, 0.088, math.radians(31.5)
LAG = 0.5
SPEED_ERROR = 0.1
# The gait's drift: it treads even at no command. The robot treading omni5 in place by a tag (robot/drift_test.py, wiki
# Robot sessions, 2026-12-12) crept 2.2 mm/s back and 1.2 mm/s sideways and turned 0.17 deg/s, mean sizes over five
# minutes. In MuJoCo (spider/drift_check.py, wiki experiment 64) the creep is about the same at any command and grows
# only off the other axes: the turn while going sideways (0.08 to 0.44 deg/s at full), sideways while turning (0.3 to
# 2.4 mm/s); the robot's drift grows alike. Each arena draws its own direction and size (normal, scaled so the mean
# size is these).
TURN_DRIFT, FORWARD_DRIFT, SIDE_DRIFT = math.radians(0.17), 0.0022, 0.0012
TURN_DRIFT_SIDE, SIDE_DRIFT_TURN = 0.44 / 0.08 - 1, 2.4 / 0.3 - 1
SONAR_X = 0.115
SONAR_MAX = 4.0
SONAR_RAYS = np.radians([-8.0, 0.0, 8.0])
SONAR_NOISE = 0.01
SONAR_DROPOUT = 0.02
OBSTACLES = 8
CELL = 0.25
GRID = 16
COLLISION = 1.0
TEST_SEEDS = list(range(1_000_000, 1_000_016))
# The real robot (--real): omni5 on the parquet, measured on 12.12.2026 (robot/captures/live-20261212, wiki Robot
# sessions): the speeds against the nominal ones above (forward 0.150 m/s, back 0.128, sideways 0.070, turning left
# 91-97 %, right 82-86 %), the turn without a turn command walking forward (18 degrees right in 5 s at full), the lag
# (it reacts within 0.1 s) and the sonar's lost echoes (14-17 % of readings).
REAL_GAINS = (0.89, 0.65, 0.80)
REAL_TURN_SKEW = 0.05 * TURN
REAL_CURVE = math.radians(-3.6)
REAL_LAG = 0.15
REAL_DROPOUT = 0.15


def parameter_count(hidden):
    return hidden * (2 + hidden) + 3 * (hidden + 1)


def unpack(params, hidden):
    """Weights of a batch of brains (n x parameter_count): into the hidden layer, and out of it."""
    k = hidden * (2 + hidden)
    return params[:, :k].reshape(-1, hidden, 2 + hidden), params[:, k:].reshape(-1, 3, hidden + 1)


class HigherBrain:
    """One higher brain, step by step as on the robot: each decision, the range (m) in, the commands out."""

    def __init__(self, params, hidden):
        self.w_in, self.w_out = (w[0] for w in unpack(np.asarray(params, float)[None], hidden))
        self.h = np.zeros(hidden)

    def __call__(self, reading):
        x = np.concatenate([[1.0, reading / SONAR_MAX], self.h])
        self.h = np.tanh(self.w_in @ x)
        return np.tanh(self.w_out @ np.concatenate([[1.0], self.h]))


def arenas(seeds):
    """Each seed's arena: half its side (m), and its obstacles' centres and radii (absent ones have radius 0)."""
    half, centres, radii = [], [], []
    for seed in seeds:
        rng = np.random.default_rng([seed, 7])
        h = rng.uniform(1.25, 2.0)
        c = rng.uniform(-h, h, (OBSTACLES, 2))
        r = rng.uniform(0.1, 0.35, OBSTACLES) * (rng.random(OBSTACLES) < 0.7)
        # Clear the start, a circle around the centre.
        d = np.linalg.norm(c, axis=1)
        far = np.maximum(d, 0.6 + RADIUS + r)
        c = np.clip(c / np.maximum(d, 1e-9)[:, None] * far[:, None], -h, h)
        half.append(h), centres.append(c), radii.append(r)
    return np.array(half), np.array(centres), np.array(radii)


def sonar(pos, heading, half, centres, radii, rng, sensor=None, grid=None):
    """
    The range (m) the sonar reads: the nearest of its rays' hits on a wall or an obstacle, with noise. sensor, if given,
    is each episode's own sonar (see robust_sensor) instead of the nominal one; grid, the posts' (fast2d.grid) if built.
    """
    if sensor is None:
        sensor = {"spread": np.full(len(pos), SONAR_RAYS[-1]), "noise": SONAR_NOISE, "dropout": SONAR_DROPOUT,
                  "blind": 0.0, "reach": SONAR_MAX}
    if fast2d is not None:
        grid = fast2d.grid(half, centres, radii) if grid is None else grid
        spread = np.broadcast_to(sensor["spread"], len(pos)).astype(float)
        best = fast2d.sonar(pos, heading, half, centres, radii, spread, *grid)
    else:
        best = nearest_hit(pos, heading, half, centres, radii, sensor["spread"])
    reading = best + rng.normal(0, 1, len(pos)) * sensor["noise"]
    lost = (rng.random(len(pos)) < sensor["dropout"]) | (best < sensor["blind"]) | (best > sensor["reach"])
    return np.clip(np.where(lost, SONAR_MAX, reading), 0.02, SONAR_MAX)


def fixed(a):
    """A read-only copy of a."""
    a = np.array(a)
    a.flags.writeable = False
    return a


def grid_of(discs):
    """The posts' grid of discs for the fast kernels: its own (Discs.grid), else one built now (holding the arenas too
    if discs has their half sides)."""
    grid = getattr(discs, "grid", None)
    return fast2d.grid(getattr(discs, "half", 0.0), discs.centres, discs.radii) if grid is None else grid


def nearest_hit(pos, heading, half, centres, radii, spread):
    """The nearest of the sonar's rays' hits on a wall or an obstacle (m), without noise."""
    origin = pos + SONAR_X * np.stack([np.cos(heading), np.sin(heading)], -1)
    best = np.full(len(pos), SONAR_MAX)
    for side in (-1, 0, 1):
        ray = side * spread
        d = np.stack([np.cos(heading + ray), np.sin(heading + ray)], -1)
        for axis in (0, 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (np.sign(d[:, axis]) * half - origin[:, axis]) / d[:, axis]
            best = np.minimum(best, np.where(t > 0, t, SONAR_MAX))
        o = origin[:, None, :] - centres
        b = np.einsum("nk,nok->no", d, o)
        disc = b * b - (np.einsum("nok,nok->no", o, o) - radii ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        hit = (disc > 0) & (t > 0) & (radii > 0)
        best = np.minimum(best, np.where(hit, t, SONAR_MAX).min(axis=1))
    return best


def robust_sensor(seeds):
    """
    Each seed's own sonar and walk, for a brain robust to what the real robot may turn out to be: the beam's half-width,
    the noise, the share of lost readings, the range below which the echo is lost (it then reads the maximum), the
    reach, the speeds' error and the lag to a new command.
    """
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 13])
        rows.append([math.radians(rng.uniform(3, 20)), rng.uniform(0.005, 0.05), rng.uniform(0, 0.15),
                     rng.uniform(0.02, 0.15), rng.uniform(2, SONAR_MAX), *np.clip(1 + 0.3 * rng.standard_normal(3),
                                                                                    0.5, 1.5), rng.uniform(0.3, 1.0)])
    return np.array(rows)


class Discs:
    """
    The flat world's physics: the robot as a disc in each seed's arena, b times over (one per brain, the seeds' episodes
    in a row for each), moving as omni3 does the commands and stopped by the walls and obstacles.
    """

    def __init__(self, seeds, b, robust=False, arena=None, margin=0.0, real=False):
        n = b * len(seeds)
        arena = arenas(seeds) if arena is None else arena
        self.half, self.centres, self.radii = (np.tile(a, (b,) + (1,) * (a.ndim - 1)) for a in arena)
        episode = [np.random.default_rng([seed, 11]).standard_normal(7) for seed in seeds]
        self.gains = np.tile([1 + SPEED_ERROR * e[:3] for e in episode], (b, 1))
        self.drift = np.tile([e[3:6] for e in episode], (b, 1)) * (
            math.sqrt(math.pi / 2) * np.array([TURN_DRIFT, FORWARD_DRIFT, SIDE_DRIFT]))
        self.heading = np.tile([math.pi * math.tanh(e[6]) for e in episode], b)
        self.rng = np.random.default_rng([seeds[0], len(seeds), 11])
        self.sensor, self.lag = None, LAG
        if robust:
            # robust may be a share: then the other episodes keep the nominal sonar and walk.
            own = robust_sensor(seeds)
            if float(robust) < 1:
                nominal = [[SONAR_RAYS[-1], SONAR_NOISE, SONAR_DROPOUT, 0.0, SONAR_MAX, *(1 + SPEED_ERROR * e[:3]), LAG]
                           for e in episode]
                chosen = np.array([np.random.default_rng([seed, 29]).random() < float(robust) for seed in seeds])
                own = np.where(chosen[:, None], own, np.array(nominal))
            own = np.tile(own, (b, 1))
            self.sensor = dict(zip(("spread", "noise", "dropout", "blind", "reach"), own[:, :5].T))
            self.gains, self.lag = own[:, 5:8], own[:, 8:9]
        # The turn's lean: per unit of turning either way, and per unit of going forward.
        self.skew = np.zeros((n, 2))
        if real:
            # The real robot's walk and sonar (REAL_GAINS): the nominal and robust ones scaled to it.
            self.gains = self.gains * np.array(REAL_GAINS)
            self.lag = np.maximum(np.asarray(self.lag, float) * REAL_LAG / LAG, DT)
            if self.sensor is None:
                self.sensor = {"spread": np.full(n, SONAR_RAYS[-1]), "noise": SONAR_NOISE, "dropout": SONAR_DROPOUT,
                               "blind": 0.0, "reach": SONAR_MAX}
            self.sensor["dropout"] = self.sensor["dropout"] + REAL_DROPOUT - SONAR_DROPOUT
            self.skew[:] = REAL_TURN_SKEW, REAL_CURVE
        self.pos = np.zeros((n, 2))
        self.velocity = np.zeros((n, 3))
        self.margin = margin

    # The posts are fixed between changes: a change sets them anew (radii = ...), which the posts' grid follows, and
    # they cannot change in place. most, if set, are radii the posts may take again (forage2d's doors, shut): the grid
    # holds them so, and swap changes the radii up to them, keeping the grid.
    @property
    def centres(self):
        return self._centres

    @centres.setter
    def centres(self, value):
        self._centres, self._grid = fixed(value), None

    @property
    def radii(self):
        return self._radii

    @radii.setter
    def radii(self, value):
        self._radii, self._grid = fixed(value), None

    @property
    def grid(self):
        """The posts' grid the fast kernels take (fast2d.grid; None without numba)."""
        if getattr(self, "_grid", None) is None and fast2d is not None:
            most = getattr(self, "most", None)
            self._grid = fast2d.grid(self.half, self.centres, self.radii if most is None else
                                     np.maximum(self.radii, most))
        return getattr(self, "_grid", None)

    def swap(self, radii):
        """The posts' radii anew, each 0 or as in most, keeping the grid: it holds them at most, and the kernels pass
        over a post of radius 0."""
        grid = self.grid
        self.radii = radii
        self._grid = grid

    def sense(self):
        return sonar(self.pos, self.heading, self.half, self.centres, self.radii, self.rng, self.sensor, self.grid)

    def walk_free(self, command):
        """The velocity (turn, forward, sideways) one step of DT with the commands takes the discs to walking free, as
        move's, lean and all, without moving them: the gait's model, as a robot dead-reckons it."""
        turn, forward, side = np.asarray(command, float).T
        target = np.stack([turn * TURN, np.where(forward > 0, FORWARD, BACK) * forward, side * SIDE], -1)
        lean = self.skew[:, 0] * np.abs(turn) + self.skew[:, 1] * np.maximum(forward, 0.0)
        cross = np.stack([1 + TURN_DRIFT_SIDE * np.abs(side), np.ones_like(side), 1 + SIDE_DRIFT_TURN * np.abs(turn)], -1)
        lag = np.ravel(np.broadcast_to(self.lag, (len(self.pos), 1)))
        self.velocity += (target * self.gains + self.drift * cross - self.velocity) * (DT / lag[:, None])
        self.velocity[:, 0] += lean * (DT / lag)

    def move(self, command):
        """One step of DT with the commands (n x 3: turn, forward, sideways); returns which discs touched something.
        Sets impact: each disc's speed (m/s) into what stopped it this step (a wall or an obstacle), -1 if nothing did."""
        self.impact = np.full(len(self.pos), -1.0)
        if fast2d is not None:
            lag = np.broadcast_to(self.lag, (len(self.pos), 1)).astype(float).ravel()
            self.heading = np.array(self.heading, float)
            return fast2d.move(np.ascontiguousarray(command, float), self.velocity, self.heading, self.pos,
                               np.ascontiguousarray(self.gains, float), np.ascontiguousarray(self.drift, float), lag,
                               self.skew,
                               self.half, self.centres, self.radii, float(self.margin), self.impact, *self.grid)
        turn, forward, side = command.T
        target = np.stack([turn * TURN, np.where(forward > 0, FORWARD, BACK) * forward, side * SIDE], -1)
        lean = self.skew[:, 0] * np.abs(turn) + self.skew[:, 1] * np.maximum(forward, 0.0)
        # The drift comes from the legs stepping unevenly, whether or not the body moves (pressed on a wall it
        # slides), so it is there at any command, growing only off the other axes (see TURN_DRIFT).
        cross = np.stack([1 + TURN_DRIFT_SIDE * np.abs(side), np.ones_like(side), 1 + SIDE_DRIFT_TURN * np.abs(turn)], -1)
        self.velocity += (target * self.gains + self.drift * cross - self.velocity) * (DT / self.lag)
        self.velocity[:, 0] += lean * (DT / np.ravel(np.broadcast_to(self.lag, (len(self.pos), 1))))
        self.heading = self.heading + self.velocity[:, 0] * DT
        c, si = np.cos(self.heading), np.sin(self.heading)
        v = self.velocity
        world = np.stack([c * v[:, 1] - si * v[:, 2], si * v[:, 1] + c * v[:, 2]], -1)
        pos = self.pos + DT * world
        touched = np.zeros(len(pos), bool)
        delta = pos[:, None, :] - self.centres
        dist = np.linalg.norm(delta, axis=2)
        inside = (dist < RADIUS + self.radii) & (self.radii > 0)
        if inside.any():
            k = inside.argmax(axis=1)
            rows = np.nonzero(inside.any(axis=1))[0]
            d = delta[rows, k[rows]] / np.maximum(dist[rows, k[rows]], 1e-9)[:, None]
            self.impact[rows] = np.maximum(0.0, -(world[rows] * d).sum(axis=1))
            pos[rows] = self.centres[rows, k[rows]] + d * (RADIUS + self.radii[rows, k[rows]])[:, None]
            touched[rows] = True
        limit = (self.half - RADIUS)[:, None]
        clipped = np.clip(pos, -limit, limit)
        walled = (clipped != pos).any(axis=1)
        into = np.where(pos > limit, world, np.where(pos < -limit, -world, 0.0)).max(axis=1)
        self.impact = np.where(walled, np.maximum(self.impact, np.maximum(into, 0.0)), self.impact)
        touched |= walled
        self.pos = clipped
        if self.margin > 0:
            # Too close counts as touching too: the legged robot reaches further than the disc.
            gap = np.where(self.radii > 0, np.linalg.norm(self.pos[:, None, :] - self.centres, axis=2) - self.radii, np.inf)
            touched |= (gap.min(axis=1) < RADIUS + self.margin) | (np.abs(self.pos).max(axis=1) >
                                                                   self.half - RADIUS - self.margin)
        return touched


def run(params, hidden, seeds, record=False, robust=False):
    """
    Every brain (rows of params) in every seed's episode: their fitness, brains x seeds. With record, also each of the
    n = brains x seeds episodes step by step: the position, heading, last sonar range and whether it touched something.
    With robust, every episode has its own sonar, speeds and lag, spread wide (robust_sensor).
    """
    params = np.atleast_2d(params)
    b, s = len(params), len(seeds)
    n = b * s
    w_in, w_out = unpack(np.repeat(params, s, axis=0), hidden)
    discs = Discs(seeds, b, robust)
    h = np.zeros((n, hidden))
    command = np.zeros((n, 3))
    visited = np.zeros((n, GRID * GRID), bool)
    contact = np.zeros(n)
    track = {"pos": [], "heading": [], "range": [], "touched": []}
    every = round(DECIDE / DT)
    for step in range(round(SECONDS / DT)):
        if step % every == 0:
            reading = discs.sense()
            r = reading / SONAR_MAX
            x = np.concatenate([np.ones((n, 1)), r[:, None], h], axis=1)
            h = np.tanh(np.einsum("nij,nj->ni", w_in, x))
            command = np.tanh(np.einsum("nij,nj->ni", w_out, np.concatenate([np.ones((n, 1)), h], axis=1)))
        touched = discs.move(command)
        contact += touched * DT
        cell = np.clip(((discs.pos + 2.0) / CELL).astype(int), 0, GRID - 1)
        visited[np.arange(n), cell[:, 0] * GRID + cell[:, 1]] = True
        if record:
            for key, value in zip(track, (discs.pos, discs.heading, reading, touched)):
                track[key].append(value.copy())
    fitness = (visited.sum(axis=1) * CELL ** 2 - COLLISION * contact).reshape(b, s)
    if record:
        return fitness, {key: np.stack(value, 1) for key, value in track.items()}
    return fitness


def evolve(args):
    import cma

    out = Path(args.run)
    state_file = out / "es.pkl"
    provenance.record(out)
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        saved = json.loads((out / "args.json").read_text())
        args.hidden, args.robust = saved["hidden"], saved.get("robust", False)
        print(f"Resuming {out} at generation {es.countiter}")
    else:
        start = np.zeros(parameter_count(args.hidden))
        if args.init:
            z = np.load(args.init)
            args.hidden, start = int(z["hidden"]), np.asarray(z["params"], float)
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        es = cma.CMAEvolutionStrategy(start, args.sigma,
                                      {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed,
                                       "verbose": -9})
        best_test = -float("inf")
    while es.countiter < args.generations:
        generation, start = es.countiter, time.time()
        seeds = np.random.default_rng(args.seed * 1_000_003 + generation).integers(0, TRAIN_END, args.episodes).tolist()
        candidates = es.ask()
        fitness = run(np.array(candidates), args.hidden, seeds, robust=args.robust).mean(axis=1)
        es.tell(candidates, (-fitness).tolist())
        test = ""
        if generation % 10 == 0 or es.countiter == args.generations:
            value = float(run(np.asarray(es.mean), args.hidden, TEST_SEEDS, robust=args.robust).mean())
            test = f"{value:.4f}"
            if value > best_test:
                best_test = value
                np.savez(out / "champion.npz", params=np.asarray(es.mean), hidden=args.hidden, generation=generation,
                         test=value)
        seconds = time.time() - start
        with open(out / "fitness.csv", "a") as f:
            f.write(f"{generation},{fitness.max():.4f},{fitness.mean():.4f},{test},{es.sigma:.4f},{seconds:.2f}\n")
        if test:
            print(f"gen {generation}: best {fitness.max():.2f} mean {fitness.mean():.2f} test {test} ({seconds:.2f} s)",
                  flush=True)
        with open(state_file.with_suffix(".tmp"), "wb") as f:
            pickle.dump((es, best_test), f)
        state_file.with_suffix(".tmp").replace(state_file)
    print(f"Best test {best_test:.4f}, champion in {out}/champion.npz")


def episodes(brain, seeds):
    """The brain's fitness and track in the given seeds' episodes, the test ones as the test ran them (the sonar's noise
    depends on the whole set of seeds)."""
    z = np.load(brain)
    every = TEST_SEEDS + [s for s in seeds if s not in TEST_SEEDS]
    index = [every.index(s) for s in seeds]
    fitness, track = run(z["params"], int(z["hidden"]), every, record=True)
    return fitness[0, index], {key: value[index] for key, value in track.items()}


def score(brain):
    z = np.load(brain)
    for robust in (False, True):
        fitness, track = run(z["params"], int(z["hidden"]), TEST_SEEDS, record=True, robust=robust)
        walked = np.linalg.norm(np.diff(track["pos"], axis=1), axis=2).sum(axis=1)
        touched = track["touched"].sum(axis=1) * DT
        print(f"{'robust' if robust else 'nominal':8} test {fitness.mean():.3f} (worst {fitness.min():.2f}), walked "
              f"{walked.mean():.1f} m, touched {touched.mean():.2f} s, in {np.mean(touched > 0) * 100:.0f} % of episodes")


def show(brain, svg, seeds):
    """Draws the brain's episodes in the given seeds' arenas side by side: the path, red where it touched something."""
    fitness, track = episodes(brain, seeds)
    paths, touches = track["pos"], track["touched"]
    half, centres, radii = arenas(seeds)
    scale, size = 100, 420
    columns = 2
    rows = -(-len(seeds) // columns)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size * columns}" height="{(size + 30) * rows}">', '<rect width="100%" height="100%" fill="white"/>']
    for i, seed in enumerate(seeds):
        ox, oy = size * (i % columns) + size / 2, (size + 30) * (i // columns) + size / 2

        def xy(p):
            return f"{ox + p[0] * scale:.1f},{oy - p[1] * scale:.1f}"

        h = half[i] * scale
        parts.append(f'<rect x="{ox - h:.1f}" y="{oy - h:.1f}" width="{2 * h:.1f}" height="{2 * h:.1f}" '
                     'fill="#f8f8f8" stroke="black" stroke-width="2"/>')
        for c, r in zip(centres[i], radii[i]):
            if r > 0:
                parts.append(f'<circle cx="{ox + c[0] * scale:.1f}" cy="{oy - c[1] * scale:.1f}" r="{r * scale:.1f}" '
                             'fill="#999"/>')
        parts.append(f'<polyline points="{" ".join(xy(p) for p in paths[i])}" fill="none" stroke="#1565c0" '
                     'stroke-width="1.5"/>')
        for p in paths[i][touches[i]]:
            parts.append(f'<circle cx="{ox + p[0] * scale:.1f}" cy="{oy - p[1] * scale:.1f}" r="2" fill="red"/>')
        parts.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{RADIUS * scale:.1f}" fill="none" stroke="#1565c0" '
                     'stroke-dasharray="4"/>')
        parts.append(f'<text x="{ox - h:.1f}" y="{oy + size / 2 + 20:.1f}" font-family="sans-serif" font-size="14">seed {seed}: '
                     f'{fitness[i]:.2f}</text>')
    parts.append("</svg>")
    Path(svg).write_text("\n".join(parts))
    print(f"fitness {fitness.mean():.3f}: {np.round(fitness, 2).tolist()}")


def gif(brain, out, seeds, speed=3, fps=10):
    """Records the brain's episodes as a GIF, speed times as fast as real time: the disc facing its way, the sonar's
    beam to what it reads, the path behind it, red while touching something."""
    from PIL import Image, ImageDraw

    from spider.show import save_gif

    fitness, track = episodes(brain, seeds)
    half, centres, radii = arenas(seeds)
    scale, size, columns = 90, 380, 2
    rows = -(-len(seeds) // columns)
    every = max(1, round(speed / (fps * DT)))
    frames = []
    for step in range(0, track["pos"].shape[1], every):
        image = Image.new("RGB", (size * columns, (size + 24) * rows), "white")
        draw = ImageDraw.Draw(image)
        for i, seed in enumerate(seeds):
            ox, oy = size * (i % columns) + size / 2, (size + 24) * (i // columns) + size / 2

            def xy(p):
                return ox + p[0] * scale, oy - p[1] * scale

            h = half[i] * scale
            draw.rectangle([ox - h, oy - h, ox + h, oy + h], fill="#f8f8f8", outline="black", width=2)
            for c, r in zip(centres[i], radii[i]):
                if r > 0:
                    x, y = xy(c)
                    draw.ellipse([x - r * scale, y - r * scale, x + r * scale, y + r * scale], fill="#999999")
            path = [xy(p) for p in track["pos"][i, :step + 1]]
            if len(path) > 1:
                draw.line(path, fill="#90b4e0", width=2)
            p, a = track["pos"][i, step], track["heading"][i, step]
            d = np.array([math.cos(a), math.sin(a)])
            sensor = p + SONAR_X * d
            draw.line([xy(sensor), xy(sensor + track["range"][i, step] * d)], fill="#2e7d32", width=1)
            x, y = xy(p)
            colour = "#d32f2f" if track["touched"][i, step] else "#1565c0"
            draw.ellipse([x - RADIUS * scale, y - RADIUS * scale, x + RADIUS * scale, y + RADIUS * scale],
                         outline=colour, width=3)
            draw.line([xy(p), xy(p + RADIUS * d)], fill=colour, width=3)
            draw.text((ox - h, oy + size / 2 + 6), f"seed {seed}: {fitness[i]:.2f}   {step * DT:4.1f} s", fill="black")
        frames.append(image)
    save_gif(frames, out, fps, colors=32)
    print(f"{out}: {len(frames)} frames, {Path(out).stat().st_size // 1024} KB")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evolve")
    e.add_argument("--run", required=True)
    e.add_argument("--generations", type=int, default=500)
    e.add_argument("--population", type=int, default=64)
    e.add_argument("--episodes", type=int, default=16)
    e.add_argument("--hidden", type=int, default=4)
    e.add_argument("--sigma", type=float, default=0.5)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--robust", action="store_true", help="every episode with its own sonar, speeds and lag")
    e.add_argument("--init", help="start from this wanderer (its hidden size wins)")
    c = sub.add_parser("score", help="a brain's test score, nominal and robust, and what it does on the test seeds")
    c.add_argument("brain")
    s = sub.add_parser("show")
    s.add_argument("brain")
    s.add_argument("svg")
    s.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS[:4])
    g = sub.add_parser("gif")
    g.add_argument("brain")
    g.add_argument("gif")
    g.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS[:4])
    g.add_argument("--speed", type=float, default=3)
    args = parser.parse_args()
    if args.command == "evolve":
        evolve(args)
    elif args.command == "score":
        score(args.brain)
    elif args.command == "show":
        show(args.brain, args.svg, args.seeds)
    else:
        gif(args.brain, args.gif, args.seeds, args.speed)


if __name__ == "__main__":
    main()


try:
    from spider import fast2d
except ImportError:
    # Without numba (on the robot): the numpy code.
    fast2d = None
