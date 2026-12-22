"""
Why a reflex brain's map has cells looked at but unknown (map_diag's lavender "blind" cells, which can seal a doorway
and cut the frontier off, issue 58): for each blind cell at the film's end, the decision that first looked at it and
the camera ray that did (the one nearest its bearing), by that ray's reading:

- bound (near limit): the reading at the camera's near limit (--camera-near), where camera_ray marks nothing;
- none read: no wall within WALL_REACH, where camera_ray's free floor stops short of the look;
- wall read, margin band before it: the band --camera-margin leaves free of marks before the reading;
- wall read, past it: behind what the ray read.

Its arguments are map_diag's (planner2d film's: a brain, an arena, a PNG), plus --box X0 X1 Y0 Y1 (m) to list the
cells in that box apart, with when they were first looked at and the readings. As exp181's films of exp177's pupil:

    SPIDER_FLAT=worlds/train/6.json python -m spider.blind_why runs/exp177-...-s1/champion.npz 2000140 x.png
        --reserve 0.5 ... --episodes 64 --first 100 --nominal --seconds 303
"""
import argparse
import math
import sys

import numpy as np

from spider import fast_reflex, forage2d, map_diag, planner2d

# Each blind cell's first look: the index of the decision (into calls) that first marked it looked at.
first = {}
# Each decision of the arena watched: (time, (x, y, heading), the camera's wall readings).
calls = []


def watch(spy_call):
    """Spy.__call__ also noting, at each decision, the cells the watched arena's look marked for the first time."""

    def call(self, o):
        k = map_diag.seen.get("k")
        agent = map_diag.seen.get("agent")
        before = agent.looked[k].copy() if k is not None and hasattr(agent, "looked") else None
        command = spy_call(self, o)
        if before is not None:
            fresh = np.flatnonzero((agent.looked[k] > 0) & (before == 0))
            pos, heading = np.ravel(o["pos"]), np.ravel(o["heading"])
            walls = np.asarray(o["walls"])[k].copy() if "walls" in o else None
            calls.append((float(o["time"]), (float(pos[2 * k]), float(pos[2 * k + 1]), float(heading[k])), walls))
            for c in fresh:
                first.setdefault(int(c), len(calls) - 1)
        return command

    return call


def kind(cell, call):
    """Why the cell, first looked at by the decision call, is blind (see the module's list); with the eye's distance
    to it and the reading of the ray nearest its bearing."""
    _, (px, py, hd), walls = call
    x = (cell // fast_reflex.GRID + 0.5) * fast_reflex.CELL - fast_reflex.EXTENT
    y = (cell % fast_reflex.GRID + 0.5) * fast_reflex.CELL - fast_reflex.EXTENT
    ex, ey = px + forage2d.CAMERA_X * math.cos(hd), py + forage2d.CAMERA_X * math.sin(hd)
    d = math.hypot(x - ex, y - ey)
    last = forage2d.WALL_RAYS - 1
    ray = min(max(int(round((fast_reflex.wrap(math.atan2(y - ey, x - ex) - hd) + forage2d.FIELD)
                            / (2 * forage2d.FIELD / last))), 0), last)
    reading = walls[ray]
    if reading <= forage2d.WALL_NEAR[ray] + 1e-9:
        why = "bound (near limit)"
    elif reading >= forage2d.WALL_REACH - 0.01:
        why = "none read"
    elif d < reading - 0.05:
        why = "wall read: margin band before it"
    else:
        why = "wall read: past it"
    return why, (x, y), d, reading


def report(args, box):
    map_diag.diagnose(args)
    k, agent = map_diag.seen["k"], map_diag.seen["agent"]
    blind = np.flatnonzero((agent.grid[k] == 0) & (agent.looked[k] > 0))
    kinds = {}
    for c in blind:
        if c not in first:
            kinds.setdefault(("never seen looked",), []).append(c)
            continue
        why, (x, y), d, reading = kind(c, calls[first[c]])
        kinds.setdefault((why,), []).append(c)
        if box is not None and box[0] <= x <= box[1] and box[2] <= y <= box[3]:
            kinds.setdefault(("box", why), []).append((calls[first[c]][0], d, reading))
    print(f"blind cells {len(blind)} (margin {float(args.camera_margin or 0.0)})")
    for key, v in sorted(kinds.items()):
        line = f"  {' / '.join(key):45s} {len(v):4d}"
        if key[0] == "box":
            times = sorted(set(round(t) for t, _, _ in v))
            readings = sorted(set(round(r, 2) for _, _, r in v))
            line += f"  first looked at t {times[:12]}{'...' if len(times) > 12 else ''}; readings {readings[:12]}"
        print(line)


if __name__ == "__main__":
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--box", type=float, nargs=4)
    own.add_argument("--targets", action="store_true")
    mine, rest = own.parse_known_args()
    map_diag.seen["targets"] = mine.targets
    map_diag.Spy.__call__ = watch(map_diag.Spy.__call__)
    planner2d.film = lambda args: report(args, mine.box)
    sys.argv[1:] = ["film"] + rest
    planner2d.main()
