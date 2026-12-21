"""When the robot of decision traces (`planner2d film ... --trace T.csv`) could read each plate's tag, and when its map
came to hold the tag's wall and the floor in front of it (issue 53):

    SPIDER_FLAT=worlds/flat.json python -m spider.plate_sight SEED A.csv [B.csv ...]

At each of a trace's decisions (its rows: the poses the brain decides at), for each plate:

- read: its tag in the camera's sight as forage2d.camera has it: nearer than REACH, inside FIELD, less than SLANT off
  its wall's normal, its plate lit and no post in the way (only the camera's misses left out); and the nearest the
  camera comes with the tag inside its field and slant, lit or dark, in the way or not;
- echo: the sonar's reading (world2d.nearest_hit: the nominal sensor's rays, without its noise and dropouts) marked as
  the reflex's map marks it without --sonar-cone, straight ahead at the reading, on the tag's wall within ALONG of it;
- floor: the first decision the reflex's frontier (fast_reflex.step's camera rays, without --occlude) holds the floor's
  block OUT in front of the tag as looked (without the teacher's give-ups, which hold a block looked too).

The arena is the film's: SPIDER_FLAT (which also sets the map's size, so it must be set) and the seed, --foods,
--apart and --charger-area as the film's."""
import argparse
import csv
import math
import os
import sys

import numpy as np

from spider import forage2d, world2d
from spider.fast_reflex import BLOCKS, CAMERA_STEPS
from spider.planner2d import BLOCK, CELL, EXTENT, GRID, UNLOOKED

ALONG = 0.5  # m along the tag's wall either side of it
OFF = 0.15  # m off the wall's line: an echo on the wall
OUT = (0.3, 1.0)  # m in front of the tag: the floor's blocks
CHUNK = 256  # decisions at a time (the posts make the arrays large)


def load(path):
    """A trace's times, places, headings and plates dark (decisions x plates)."""
    rows = list(csv.DictReader(open(path)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    dark = np.array([[c == "1" for c in r["dark"]] for r in rows], bool)
    return col("t"), np.stack([col("x"), col("y")], 1), col("heading"), dark


def cells(points):
    """The map's cells of points (..., 2) as fast_reflex.cell has them, and whether inside the map."""
    i = np.floor((points[..., 0] + EXTENT) / CELL).astype(int)
    j = np.floor((points[..., 1] + EXTENT) / CELL).astype(int)
    inside = (i >= 0) & (i < GRID) & (j >= 0) & (j < GRID)
    return np.clip(i, 0, GRID - 1) * GRID + np.clip(j, 0, GRID - 1), inside


def sight(seed, pos, heading, dark, foods=4, apart=True, area=None):
    """Per decision and plate: read, the nearest the camera comes with the tag in its field and slant (m), the echoes
    on its wall near it and their ranges (m, inf where none); and per plate and OUT, the first decision its floor is
    held looked (-1 never). Also the tags and normals. area: a charger per area m² (forage2d.world)."""
    (half, centres, radii), tags, normals = forage2d.world([seed], foods, apart, area)
    half, tags, normals = half[0], tags[0], normals[0]
    real = radii[0] > 0
    centres, radii = centres[0][real], radii[0][real]
    n = len(pos)
    forward = np.stack([np.cos(heading), np.sin(heading)], 1)
    eye = pos + forage2d.CAMERA_X * forward
    v = tags[None] - eye[:, None]
    distance = np.linalg.norm(v, axis=2)
    bearing = (np.arctan2(v[..., 1], v[..., 0]) - heading[:, None] + math.pi) % (2 * math.pi) - math.pi
    facing = -np.einsum("nfk,fk->nf", v, normals) / np.maximum(distance, 1e-9)
    angles = (np.abs(bearing) < forage2d.FIELD) & (facing > math.cos(forage2d.SLANT))
    blocked = np.zeros((n, len(tags)), bool)
    ranges = np.zeros(n)
    for s in range(0, n, CHUNK):
        e, w, d = eye[s:s + CHUNK], v[s:s + CHUNK], distance[s:s + CHUNK]
        u = np.clip(np.einsum("nok,nfk->nfo", centres[None] - e[:, None], w) / np.maximum(d ** 2, 1e-9)[..., None],
                    0, 1)
        closest = e[:, None, None] + u[..., None] * w[:, :, None]
        blocked[s:s + CHUNK] = (np.linalg.norm(closest - centres[None, None], axis=3) < radii).any(axis=2)
        m = len(e)
        ranges[s:s + CHUNK] = world2d.nearest_hit(pos[s:s + CHUNK], heading[s:s + CHUNK], half,
                                                  np.broadcast_to(centres, (m,) + centres.shape),
                                                  np.broadcast_to(radii, (m,) + radii.shape),
                                                  np.full(m, world2d.SONAR_RAYS[-1]))
    read = angles & (distance < forage2d.REACH) & ~dark[:, :len(tags)] & ~blocked
    nearest = np.where(angles, distance, np.inf).min(axis=0)
    mark = pos + (world2d.SONAR_X + ranges)[:, None] * forward
    rel = mark[:, None] - tags[None]
    along = np.abs(np.einsum("nfk,fk->nf", rel, np.stack([-normals[:, 1], normals[:, 0]], 1)))
    off = np.abs(np.einsum("nfk,fk->nf", rel, normals))
    echo = (ranges < world2d.SONAR_MAX - 0.1)[:, None] & (along < ALONG) & (off < OFF)
    rays = heading[:, None] - forage2d.FIELD + np.arange(7) * (2 * forage2d.FIELD / 6)
    steps = np.arange(CAMERA_STEPS) * (CELL / 2)
    points = eye[:, None, None] + steps[None, None, :, None] * np.stack([np.cos(rays), np.sin(rays)], -1)[:, :, None]
    k, inside = cells(points)
    first = np.full(GRID * GRID, n)
    np.minimum.at(first, k[inside], np.broadcast_to(np.arange(n)[:, None, None], k.shape)[inside])
    need = math.ceil(UNLOOKED * BLOCK * BLOCK)
    floor = np.full((len(tags), len(OUT)), -1)
    for f in range(len(tags)):
        for o, out in enumerate(OUT):
            c, _ = cells(tags[f] + out * normals[f])
            b = (c // GRID) // BLOCK * BLOCKS + (c % GRID) // BLOCK
            i0, j0 = (b // BLOCKS) * BLOCK, (b % BLOCKS) * BLOCK
            looked = np.sort([first[(i0 + a) * GRID + j0 + q] for a in range(BLOCK) for q in range(BLOCK)])
            floor[f, o] = looked[need - 1] if looked[need - 1] < n else -1
    return read, nearest, echo, np.where(echo, ranges[:, None], np.inf), floor, tags, normals


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("seed", type=int, help="the arena (film's seed)")
    p.add_argument("traces", nargs="+")
    p.add_argument("--foods", type=int, default=4, help="the film's --foods")
    p.add_argument("--apart", action=argparse.BooleanOptionalAction, default=True,
                   help="the tags apart as the film had them (its --apart; default: yes)")
    p.add_argument("--charger-area", type=float, help="the film's --charger-area (m² of rooms a charger)")
    args = p.parse_args()
    if not os.environ.get("SPIDER_FLAT"):
        sys.exit("SPIDER_FLAT must be the film's: it sets the arena and the map's size")
    for path in args.traces:
        t, pos, heading, dark = load(path)
        read, nearest, echo, ranges, floor, tags, _ = sight(args.seed, pos, heading, dark, args.foods, args.apart,
                                                             args.charger_area)
        print(f"{path}: {len(t)} decisions to {t[-1]:.0f} s")
        for f in range(len(tags)):
            seen = np.flatnonzero(read[:, f])
            heard = np.flatnonzero(echo[:, f])
            parts = [f"read {len(seen)}" + (f" from {t[seen[0]]:.0f} s" if len(seen) else ""),
                     f"nearest in its field {nearest[f]:.2f} m",
                     f"{len(heard)} echoes on its wall" + (f" from {t[heard[0]]:.0f} s, "
                                                          f"{ranges[heard, f].min():.2f}-{ranges[heard, f].max():.2f} m"
                                                          if len(heard) else ""),
                     "floor " + ", ".join(f"{out:g} m out looked " + (f"at {t[floor[f, o]]:.0f} s" if floor[f, o] >= 0
                                                                      else "never") for o, out in enumerate(OUT))]
            print(f"  plate {f} ({tags[f][0]:.2f}, {tags[f][1]:.2f}): " + "; ".join(parts))


if __name__ == "__main__":
    main()
