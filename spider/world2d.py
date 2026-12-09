"""
A flat world for the higher brain: the robot is a disc that moves as the walking brain (omni3) does the commands, in a
walled arena with round obstacles, sensing only the ultrasonic range ahead. The higher brain, a tiny recurrent network
from the range to the commands (turn, forward, sideways), is evolved here with separable CMA-ES, as the walking brains
are in spider/evolve.py; a generation of thousands of discs takes a fraction of a second on the CPU, so no GPU or MuJoCo.

The drive is to wander without bumping into things: the fitness is the floor area visited (cells of CELL metres) minus
COLLISION square metres for every second in contact with a wall or an obstacle. The distance walked would be cheated by
circling in the open.

The disc's speeds for commands of 1 are omni3's in MuJoCo (wiki, Walking on command); every episode scales them
by its own errors and adds a drift, and the robot reaches a new command with a lag. The walking brain was evolved with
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

DT = 0.1
SECONDS = 60.0
DECIDE = 1.0
RADIUS = 0.28
FORWARD, BACK, SIDE, TURN = 0.195, 0.168, 0.088, math.radians(29.0)
LAG = 0.5
SPEED_ERROR = 0.1
DRIFT, TURN_DRIFT = 0.01, math.radians(1.0)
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


def sonar(pos, heading, half, centres, radii, rng):
    """The range (m) the sonar reads: the nearest of its rays' hits on a wall or an obstacle, with noise."""
    origin = pos + SONAR_X * np.stack([np.cos(heading), np.sin(heading)], -1)
    best = np.full(len(pos), SONAR_MAX)
    for ray in SONAR_RAYS:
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
    reading = best + rng.normal(0, SONAR_NOISE, len(pos))
    return np.clip(np.where(rng.random(len(pos)) < SONAR_DROPOUT, SONAR_MAX, reading), 0.02, SONAR_MAX)


def run(params, hidden, seeds, record=False):
    """
    Every brain (rows of params) in every seed's episode: their fitness, brains x seeds. With record, also each of the
    n = brains x seeds episodes step by step: the position, heading, last sonar range and whether it touched something.
    """
    params = np.atleast_2d(params)
    b, s = len(params), len(seeds)
    n = b * s
    w_in, w_out = unpack(np.repeat(params, s, axis=0), hidden)
    half, centres, radii = (np.tile(a, (b,) + (1,) * (a.ndim - 1)) for a in arenas(seeds))
    episode = [np.random.default_rng([seed, 11]).standard_normal(7) for seed in seeds]
    gains = np.tile([1 + SPEED_ERROR * e[:3] for e in episode], (b, 1))
    drift = np.tile([e[3:6] for e in episode], (b, 1)) * np.array([TURN_DRIFT, DRIFT, DRIFT])
    heading = np.tile([math.pi * math.tanh(e[6]) for e in episode], b)
    rng = np.random.default_rng([seeds[0], len(seeds), 11])

    pos = np.zeros((n, 2))
    h = np.zeros((n, hidden))
    command = np.zeros((n, 3))
    velocity = np.zeros((n, 3))
    visited = np.zeros((n, GRID * GRID), bool)
    contact = np.zeros(n)
    track = {"pos": [], "heading": [], "range": [], "touched": []}
    every = round(DECIDE / DT)
    for step in range(round(SECONDS / DT)):
        if step % every == 0:
            reading = sonar(pos, heading, half, centres, radii, rng)
            r = reading / SONAR_MAX
            x = np.concatenate([np.ones((n, 1)), r[:, None], h], axis=1)
            h = np.tanh(np.einsum("nij,nj->ni", w_in, x))
            command = np.tanh(np.einsum("nij,nj->ni", w_out, np.concatenate([np.ones((n, 1)), h], axis=1)))
        turn, forward, side = command.T
        target = np.stack([turn * TURN, np.where(forward > 0, FORWARD, BACK) * forward, side * SIDE], -1)
        velocity += (target * gains + drift - velocity) * (DT / LAG)
        heading = heading + velocity[:, 0] * DT
        c, si = np.cos(heading), np.sin(heading)
        pos = pos + DT * np.stack([c * velocity[:, 1] - si * velocity[:, 2], si * velocity[:, 1] + c * velocity[:, 2]], -1)

        touched = np.zeros(n, bool)
        delta = pos[:, None, :] - centres
        dist = np.linalg.norm(delta, axis=2)
        inside = (dist < RADIUS + radii) & (radii > 0)
        if inside.any():
            k = inside.argmax(axis=1)
            rows = np.nonzero(inside.any(axis=1))[0]
            d = delta[rows, k[rows]] / np.maximum(dist[rows, k[rows]], 1e-9)[:, None]
            pos[rows] = centres[rows, k[rows]] + d * (RADIUS + radii[rows, k[rows]])[:, None]
            touched[rows] = True
        limit = (half - RADIUS)[:, None]
        clipped = np.clip(pos, -limit, limit)
        touched |= (clipped != pos).any(axis=1)
        pos = clipped
        contact += touched * DT
        cell = np.clip(((pos + 2.0) / CELL).astype(int), 0, GRID - 1)
        visited[np.arange(n), cell[:, 0] * GRID + cell[:, 1]] = True
        if record:
            for key, value in zip(track, (pos, heading, reading, touched)):
                track[key].append(value.copy())
    fitness = (visited.sum(axis=1) * CELL ** 2 - COLLISION * contact).reshape(b, s)
    if record:
        return fitness, {key: np.stack(value, 1) for key, value in track.items()}
    return fitness


def evolve(args):
    import cma

    out = Path(args.run)
    state_file = out / "es.pkl"
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        args.hidden = json.loads((out / "args.json").read_text())["hidden"]
        print(f"Resuming {out} at generation {es.countiter}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        es = cma.CMAEvolutionStrategy(np.zeros(parameter_count(args.hidden)), args.sigma,
                                      {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed,
                                       "verbose": -9})
        best_test = -float("inf")
    while es.countiter < args.generations:
        generation, start = es.countiter, time.time()
        seeds = np.random.default_rng(args.seed * 1_000_003 + generation).integers(0, 2 ** 31, args.episodes).tolist()
        candidates = es.ask()
        fitness = run(np.array(candidates), args.hidden, seeds).mean(axis=1)
        es.tell(candidates, (-fitness).tolist())
        test = ""
        if generation % 10 == 0 or es.countiter == args.generations:
            value = float(run(np.asarray(es.mean), args.hidden, TEST_SEEDS).mean())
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
    elif args.command == "show":
        show(args.brain, args.svg, args.seeds)
    else:
        gif(args.brain, args.gif, args.seeds, args.speed)


if __name__ == "__main__":
    main()
