"""How good the brain's memory map is (Plan item 27): the map as the brain holds it (spider/memory_map.py) against the
true world, so that a mend of the map is judged on the map's own numbers and not only by deaths. The map is in the
frame the brain starts in, which at the start is the true one (the told pose starts true, forage2d.run), so a cell's
centre is taken as a true place as it is: a pose gone wrong since moves the walls it draws, and that is part of the
map's error. At 60, 300, 900, 1800, 3600 and 7200 s and at the episode's last decision ("end"; a time at the end
itself, as 3600 of 3600 s, is that row), each robot alive then:

    pose:        heading off (deg, absolute) and position off (m) of the pose the memory last took (mended, with
                 SPIDER_POSE_FIX) from the true one;
    precision:   the share of the map's obstacle cells (above OBSTACLE) whose centre lies within NEAR (0.15 m) of a
                 true surface (or inside one); stray: the count of those FAR (0.3 m) or more off, out on the floor
                 where they can close a doorway (issue 48);
    recall:      the share of the true surface cells (the cells touching a solid, centre within HALF of it, beside the
                 floor the robot can reach) in the seen area (within SEEN, 2 cells, of a free cell) that have an
                 obstacle cell within one cell;
    false free:  the share (and count) of the map's free cells (below 0) whose centre lies deeper than DEEP (0.05 m)
                 in a solid or on floor the robot cannot reach (past a wall: the error that opens a way through it);
    explored:    the area (m²) of the cells the map knows (free or obstacle) and the share of the true floor (the floor
                 reachable from the start) it knows;
    mats:        each remembered mat's distance to the nearest true plate (its mean), the remembered mats with no true
                 plate within MAT_NEAR (0.5 m; false), and the true plates in the seen area with none remembered within
                 MAT_NEAR (missed).

It runs planner2d score (its arguments as they are; only a reflex brain, FastReflex, has a map) with a hook that only
reads, and writes a TSV (a row an arena, world and time) and prints each time's medians and 90th percentiles over the
arenas, each world apart:

    SPIDER_FLAT=worlds/train/1.json python -m spider.map_eval OUT.tsv score runs/exp93-memory/champion.npz --teach ...

The metrics (truth_grid, map_metrics) take a grid, poses and posts alone, so a real robot's log can be read the same
way: its map and believed pose from the brain, the true pose and the floor plan's posts (flat.posts) from the overhead
camera, the two frames tied by frame.
"""
import math
import sys
from collections import deque

import numpy as np

from spider import fast_reflex, planner2d, world2d
from spider.planner2d import CELL, EXTENT, OBSTACLE

TIMES = (60, 300, 900, 1800, 3600, 7200)
NEAR = 0.15
HALF = CELL / 2
DEEP = 0.05
SEEN = 2
MAT_NEAR = 0.5
# The signed distances are kept only this far out from the posts: no threshold reads farther.
FAR = 0.3


def centres_of(n, extent=EXTENT, cell=CELL):
    """The centres (m) of an n x n map's cells, (n, n, 2): cell (i, j) spans x from -extent + i * cell."""
    c = -extent + (np.arange(n) + 0.5) * cell
    return np.stack(np.meshgrid(c, c, indexing="ij"), -1)


def spread(mask, k):
    """mask grown by k cells every way (a square)."""
    out = mask.copy()
    n, m = mask.shape
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            out[max(di, 0):n + min(di, 0), max(dj, 0):m + min(dj, 0)] |= \
                mask[max(-di, 0):n + min(-di, 0), max(-dj, 0):m + min(-dj, 0)]
    return out


def truth_grid(centres, radii, start, n, extent=EXTENT, cell=CELL):
    """The true world on an n x n map's cells from its posts (centres, radii; radius 0: none) and the robot's start:
    each cell centre's signed distance to the nearest solid (m, negative inside, at most FAR), the floor (the cells
    reachable from the start's through centres more than HALF clear, 4-connected, and the clear cells beside them)
    and the surface (cells within HALF of a solid beside the floor)."""
    centres, radii = np.asarray(centres, float).reshape(-1, 2), np.asarray(radii, float).ravel()
    keep = radii > 0
    centres, radii = centres[keep], radii[keep]
    d = np.full(n * n, FAR)
    if len(radii):
        k = int(math.ceil((radii.max() + FAR) / cell)) + 1
        offsets = np.arange(-k, k + 1)
        base = np.floor((centres + extent) / cell).astype(int)
        i = base[:, 0, None, None] + offsets[None, :, None]
        j = base[:, 1, None, None] + offsets[None, None, :]
        i, j = np.broadcast_arrays(i, j)
        x, y = -extent + (i + 0.5) * cell, -extent + (j + 0.5) * cell
        dist = np.hypot(x - centres[:, 0, None, None], y - centres[:, 1, None, None]) - radii[:, None, None]
        inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        np.minimum.at(d, (i * n + j)[inside], dist[inside])
    d = d.reshape(n, n)
    clear = d > HALF
    flooded = np.zeros((n, n), bool)
    s = tuple(np.floor((np.asarray(start, float) + extent) / cell).astype(int))
    todo = deque([s] if 0 <= s[0] < n and 0 <= s[1] < n and clear[s] else [])
    while todo:
        a, b = todo.popleft()
        if flooded[a, b]:
            continue
        flooded[a, b] = True
        for p, q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= p < n and 0 <= q < n and clear[p, q] and not flooded[p, q]:
                todo.append((p, q))
    beside = spread(flooded, 1)
    return {"d": d, "floor": flooded | ((d > 0) & beside), "surface": (d <= HALF) & beside,
            "void": clear & ~flooded}


def framed(points, frame, back=False):
    """Points (m) in the map's frame turned and moved into the true one by frame (dx, dy, turn rad; None: the same),
    or with back from the true frame into the map's."""
    points = np.asarray(points, float).reshape(-1, 2)
    if frame is None:
        return points
    c, s = math.cos(frame[2]), math.sin(frame[2])
    turn = np.array([[c, s], [-s, c]])
    return (points - np.asarray(frame[:2], float)) @ turn.T if back else points @ turn + np.asarray(frame[:2], float)


def map_metrics(grid, truth, believed, true, mats=(), plates=(), extent=EXTENT, cell=CELL, frame=None):
    """One map's numbers (see the module's docstring): grid (n x n log-odds, the memory's), truth (truth_grid's, in the
    true frame), believed and true poses ((x, y), heading rad), the remembered mats ((x, y) each) and the true plates'
    places (x, y), with frame tying the map's frame to the true one (framed; None: the same, as in the model). All is
    measured in the map's frame, the truth taken there."""
    g = np.asarray(grid, float)
    n = g.shape[0]
    d, floor, surface, void = truth["d"], truth["floor"], truth["surface"], truth["void"]
    if frame is not None:
        # Each of the map's cells takes the true cell its centre falls in.
        ij = np.floor((framed(centres_of(n, extent, cell).reshape(-1, 2), frame) + extent) / cell).astype(int)
        ok = ((ij >= 0) & (ij < n)).all(axis=1)
        ij = np.clip(ij, 0, n - 1)
        pick = lambda a, off: np.where(ok, a[ij[:, 0], ij[:, 1]], off).reshape(n, n)
        d, floor, surface, void = pick(d, FAR), pick(floor, False), pick(surface, False), pick(void, True)
    free, wall = g < 0, g > OBSTACLE
    seen = spread(free, SEEN)
    (bx, by), bh = believed
    (tx, ty), th = true
    (tx, ty), = framed([tx, ty], frame, back=True)
    th -= 0.0 if frame is None else frame[2]
    out = {"heading": abs(math.degrees((bh - th + math.pi) % (2 * math.pi) - math.pi)),
           "position": math.hypot(bx - tx, by - ty), "walls": int(wall.sum()),
           "precision": float(np.mean(d[wall] <= NEAR)) if wall.any() else math.nan,
           "stray": int(np.sum(d[wall] >= FAR))}
    looked = surface & seen
    out["surface"] = int(looked.sum())
    out["recall"] = float(np.mean(spread(wall, 1)[looked])) if looked.any() else math.nan
    wrong = free & ((d < -DEEP) | void)
    out["free"], out["false_free"] = int(free.sum()), int(wrong.sum())
    out["false_free_share"] = float(wrong.sum() / free.sum()) if free.any() else math.nan
    known = free | wall
    out["explored"] = float(known.sum() * cell * cell)
    out["floor_known"] = float(np.mean(known[floor])) if floor.any() else math.nan
    mats = np.asarray(mats, float).reshape(-1, 2)
    plates = framed(plates, frame, back=True)
    gap = np.linalg.norm(mats[:, None] - plates[None], axis=2)
    nearest = gap.min(axis=1) if len(plates) else np.full(len(mats), np.inf)
    out["mats"] = len(mats)
    out["mat_error"] = float(np.mean(nearest)) if len(mats) and len(plates) else math.nan
    out["false_mats"] = int(np.sum(nearest > MAT_NEAR))
    ij = np.floor((plates + extent) / cell).astype(int)
    on = ((ij >= 0) & (ij < n)).all(axis=1)
    in_view = np.zeros(len(plates), bool)
    in_view[on] = seen[ij[on, 0], ij[on, 1]]
    held = (gap <= MAT_NEAR).any(axis=0)
    out["plates_seen"], out["missed_mats"] = int(in_view.sum()), int(np.sum(in_view & ~held))
    return out


COLUMNS = ("heading", "position", "walls", "precision", "stray", "surface", "recall", "free", "false_free",
           "false_free_share", "explored", "floor_known", "mats", "mat_error", "false_mats", "plates_seen",
           "missed_mats")


class Recorder:
    """Hooks planner2d.run (which world, which arenas, how long) and FastReflex.__call__ (after the brain's decision,
    at the times only, reading its memory), keeping the rows."""

    def __init__(self, times=TIMES):
        self.times, self.rows, self.run = tuple(times), [], None
        self.truths = {}

    def install(self):
        run, call = planner2d.run, fast_reflex.FastReflex.__call__

        def hooked_run(model, params, seeds, args, *rest, robust=False, **kw):
            self.run = {"seeds": list(seeds), "world": "robust" if robust else "nominal",
                        "seconds": float(args.seconds), "next": 0, "start": None, "ended": False}
            try:
                return run(model, params, seeds, args, *rest, robust=robust, **kw)
            finally:
                self.run = None

        def hooked_call(brain, o):
            command = call(brain, o)
            if self.run is not None:
                self.look(brain, o)
            return command

        planner2d.run, fast_reflex.FastReflex.__call__ = hooked_run, hooked_call

    def look(self, brain, o):
        state, t = self.run, float(o["time"])
        if state["start"] is None:
            state["start"] = np.array(o["truth"]["pos"], float)
        due = state["next"] < len(self.times) and t >= self.times[state["next"]]
        end = not state["ended"] and t >= state["seconds"] - world2d.DECIDE - 1e-9
        if not (due or end):
            return
        labels = []
        if due:
            while state["next"] < len(self.times) and t >= self.times[state["next"]]:
                state["next"] += 1
            labels.append(str(self.times[state["next"] - 1]))
        if end:
            state["ended"] = True
            labels.append("end")
        self.measure(brain.memory, o, labels, t)

    def truth_of(self, centres, radii, start):
        key = (centres.tobytes(), radii.tobytes(), start.tobytes())
        if key not in self.truths:
            self.truths[key] = truth_grid(centres, radii, start, fast_reflex.GRID)
        return self.truths[key]

    def measure(self, memory, o, labels, t):
        from spider import flat
        truth, state = o["truth"], self.run
        alive = np.ravel(o["alive"]).astype(bool)
        tags, dock = np.asarray(truth["tags"], float), np.asarray(truth["dock"], float)
        for r in np.flatnonzero(alive):
            world = self.truth_of(np.asarray(truth["centres"][r], float), np.asarray(truth["radii"][r], float),
                                  state["start"][r])
            pos, heading, _ = memory.pose(r)
            mats = [(m["x"], m["y"]) for m in memory.mats(r)]
            plates = dock[r][flat.present(tags[r])]
            m = map_metrics(memory.grid(r), world, (pos, heading),
                            (truth["pos"][r], float(truth["heading"][r])), mats, plates)
            for label in labels:
                self.rows.append({"world": state["world"], "seed": state["seeds"][r], "time": label, "t": t, **m})

    def write(self, path):
        with open(path, "w") as f:
            f.write("\t".join(["world", "seed", "time", "t", *COLUMNS]) + "\n")
            for row in self.rows:
                f.write("\t".join([row["world"], str(row["seed"]), row["time"], f"{row['t']:g}",
                                   *(f"{row[c]:.6g}" for c in COLUMNS)]) + "\n")


SUMMARY = (("heading", "heading°", 1), ("position", "pos m", 2), ("precision", "prec", 2), ("stray", "stray", 0),
           ("recall", "recall", 2), ("false_free_share", "falsefree", 3), ("false_free", "ff cells", 0), ("explored", "known m²", 0),
           ("floor_known", "floor", 2), ("mat_error", "mat m", 2), ("false_mats", "false mats", 1),
           ("missed_mats", "missed", 1))


def summary(rows, times=TIMES):
    """Each world's and time's medians / 90th percentiles over the arenas alive, as text."""
    lines = []
    labels = [str(t) for t in times] + ["end"]
    for world in ("nominal", "robust"):
        mine = [r for r in rows if r["world"] == world]
        if not mine:
            continue
        lines.append(f"{world}: median / p90 over the arenas alive")
        lines.append(f"{'time':>5} {'n':>3} " + " ".join(f"{name:>12}" for _, name, _ in SUMMARY))
        for label in labels:
            at = [r for r in mine if r["time"] == label]
            if not at:
                continue
            cells = []
            for key, _, digits in SUMMARY:
                v = np.array([r[key] for r in at], float)
                v = v[np.isfinite(v)]
                cells.append(f"{np.median(v):.{digits}f}/{np.percentile(v, 90):.{digits}f}" if len(v) else "-")
            lines.append(f"{label:>5} {len(at):3d} " + " ".join(f"{c:>12}" for c in cells))
    return "\n".join(lines)


def main():
    out, args = sys.argv[1], sys.argv[2:]
    recorder = Recorder()
    recorder.install()
    sys.argv = ["planner2d"] + args
    try:
        planner2d.main()
    finally:
        recorder.write(out)
        print(summary(recorder.rows))
        print(out)


if __name__ == "__main__":
    main()
