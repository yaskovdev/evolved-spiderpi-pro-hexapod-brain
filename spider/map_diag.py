"""One arena of a reflex brain (or its teacher, --teach) or an oracle, recorded: a timeline every 30 s (where it is,
its battery, asleep or not, the touching, the chargers' dark times), its map's occupied cells by how far they are from
the nearest true surface (stray ones can close a doorway, issue 48), and a PNG of the map (the reflex brain's, or
oracle-sonar-map's) over the true walls and posts with its way, its touches (black dots), the plates (orange: lit at
the end, grey: dark) and where it ended (a cross). Its arguments are planner2d film's, the PNG for the GIF:

    SPIDER_FLAT=worlds/train/4.json python -m spider.map_diag runs/exp93-memory/champion.npz 2000003 x.png --teach
        --nominal --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ...

Alone an arena draws other noise than in score's batch (one generator a batch): with score's --episodes (and --first)
it runs that batch and shows the arena as score ran it.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from spider import fast_reflex, forage2d, planner2d

seen = {}
batch = {}


class Spy:
    """An agent as it is, keeping the world's truth from its first observation (where the plates are)."""

    def __init__(self, agent):
        object.__setattr__(self, "agent", agent)

    def __call__(self, o):
        if "truth" not in seen:
            seen["truth"] = o["truth"]
            seen["centres"], seen["radii"] = np.array(o["truth"]["centres"]), np.array(o["truth"]["radii"])
        return self.agent(o)

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def __setattr__(self, name, value):
        setattr(self.agent, name, value)


def spied(make):
    def made(*args, **kwargs):
        seen["agent"] = make(*args, **kwargs)
        return Spy(seen["agent"])

    return made


def cells_of(grid):
    """The centres (m) of a map's occupied cells."""
    i, j = np.divmod(np.flatnonzero(grid > planner2d.OBSTACLE), fast_reflex.GRID)
    return np.stack([-fast_reflex.EXTENT + (i + 0.5) * fast_reflex.CELL,
                     -fast_reflex.EXTENT + (j + 0.5) * fast_reflex.CELL], axis=1)


def diagnose(args):
    planner2d.limit_threads(2)
    args = planner2d.settings(args.brain, args)
    model = planner2d.Model(args.model, args.device)
    params = planner2d.brain_params(args)
    planner2d.make_oracle, planner2d.make_reflex = spied(planner2d.make_oracle), spied(planner2d.make_reflex)
    seeds, k = [args.seed], 0
    if batch:
        first = planner2d.EPISODE_BASE + batch.get("first", 0)
        seeds = list(range(first, first + batch["episodes"]))
        k = seeds.index(args.seed)
        start = k - k % planner2d.SCORE_BATCH
        seeds, k = seeds[start:start + planner2d.SCORE_BATCH], k - start
    stats = {}
    fitness, track = planner2d.run(model, params, seeds, args, record="light", robust=not args.nominal,
                                   device=args.device, stats=stats, sight=True)
    t = {key: np.asarray(v)[k] for key, v in track.items()}
    pos, battery, touched, asleep, gone = t["pos"], t["battery"], t["touched"], t["asleep"], t["gone"]
    centres, radii = seen["centres"][k], seen["radii"][k]
    docks, pad = np.asarray(seen["truth"]["dock"])[k], float(np.ravel(seen["truth"]["pad"])[0])
    alive = battery > 0
    every = round(30 / forage2d.DT)
    print(f"score {np.ravel(fitness)[k]:.6g}, lived {alive.sum() * forage2d.DT:.1f} s, touching "
          f"{touched.sum() * forage2d.DT:.1f} s, {np.ravel(stats['blows'])[k]:.0f} blows, {t['ate'].sum()} meals; plates "
          + ", ".join(f"{q}: ({x:.2f}, {y:.2f})" for q, (x, y) in enumerate(docks)))
    print("    t      x      y battery asleep touching (s)  dark (s) of each charger")
    for s in range(0, len(battery), every):
        print(f"{s * forage2d.DT:5.0f} {pos[s, 0]:6.2f} {pos[s, 1]:6.2f} {battery[s]:7.3f} {int(asleep[s]):6d} "
              f"{touched[s:s + every].sum() * forage2d.DT:12.1f}  {np.round(gone[s]).tolist()}")
        if battery[s] <= 0:
            break
    agent = seen["agent"]
    brain = agent if hasattr(agent, "grid") else getattr(agent, "brain", None)
    cells = cells_of(brain.grid[k]) if brain is not None else np.zeros((0, 2))
    real = radii > 0
    if len(cells):
        off = (np.linalg.norm(cells[:, None] - centres[real][None], axis=2) - radii[real][None]).min(axis=1)
        print(f"the map: {len(cells)} occupied cells; from the nearest true surface: " +
              ", ".join(f"{lo:g}-{hi:g} m {np.mean((off >= lo) & (off < hi)):.0%}"
                        for lo, hi in ((-9, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 99))))
    draw(args.gif, pos[alive], touched & alive, centres[real], radii[real], cells, docks, pad, gone[alive][-1])
    print(args.gif)


def draw(path, way, touched, centres, radii, cells, docks, pad, dark):
    lo, hi = np.min(centres - radii[:, None], axis=0) - 0.2, np.max(centres + radii[:, None], axis=0) + 0.2
    size = 1200
    scale = size / float(np.max(hi - lo))
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    xy = lambda p: ((p[0] - lo[0]) * scale, size - (p[1] - lo[1]) * scale)
    for c, r in zip(centres, radii):
        (x, y), rr = xy(c), r * scale
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill="#bbbbbb")
    h = fast_reflex.CELL * scale / 2
    for c in cells:
        x, y = xy(c)
        d.rectangle([x - h, y - h, x + h, y + h], fill="#d32f2f")
    for s in range(1, len(way)):
        f = s / len(way)
        d.line([xy(way[s - 1]), xy(way[s])], fill=(int(255 * f), 0, int(255 * (1 - f))), width=2)
    for s in np.flatnonzero(touched[:len(way)]):
        x, y = xy(way[s])
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill="black")
    for q, (c, g) in enumerate(zip(docks, dark)):
        (x, y), rr = xy(c), pad * scale
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline="#9e9e9e" if g else "#f9a825", width=3)
        d.text((x + 6, y + 6), str(q), fill="black")
    x, y = xy(way[-1])
    d.line([x - 8, y - 8, x + 8, y + 8], fill="black", width=3)
    d.line([x - 8, y + 8, x + 8, y - 8], fill="black", width=3)
    img.save(path)


if __name__ == "__main__":
    for flag in ("--episodes", "--first"):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            batch[flag[2:]] = int(sys.argv[i + 1])
            del sys.argv[i:i + 2]
    if batch and "episodes" not in batch:
        sys.exit("--first goes with --episodes (score's)")
    planner2d.film = diagnose
    sys.argv[1:1] = ["film"]
    planner2d.main()
