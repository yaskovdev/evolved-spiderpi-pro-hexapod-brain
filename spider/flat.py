"""The flat (worlds/flat.json): the robot's home as a held-out test arena (issue 38). Loads it and draws it, to check it
against the floor plan:

    python -m spider.flat [FLAT] --png flat.png [--check ARENAS]

(--check: the starts and mats placed as the judge places them, in each room and in ARENAS arenas; see check).

With SPIDER_FLAT set to a flat's file (or several, see worlds), forage2d.world gives the flat instead of its square arenas (see arena): its
walls, built-in fixtures and closed doors (the doors named in SPIDER_FLAT_CLOSED, comma-separated; the balcony's if
unset) as rows of overlapping posts, which the sonar, the camera and the touching already know; the chargers on its
walls (as many as forage2d's foods, or with an area one per that many m² of its rooms: chargers), and the robot's start
in a room it can reach them from. planner2d's map then covers the whole flat (EXTENT). With SPIDER_DOORS
(forage2d.DOORS) the doors but the balcony's open and shut during a life, the starts and chargers placed with them open
(worlds).
"""
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from spider.world2d import RADIUS

FLAT = Path(__file__).resolve().parent.parent / "worlds" / "flat.json"


def load(path=FLAT):
    """The flat as saved: outline (the floor's edge, a polygon), walls (boxes inside it), doors (each a box that is a
    wall when closed), fixtures, rooms. A fixture is a box (built in, or furniture the robot does not fit under: a
    wardrobe, a sofa, a bed) or posts [x, y, radius] (the legs of furniture it fits under: a table); furniture is marked
    "furniture". What goes in as legs: TABLE_RULE."""
    return json.loads(Path(path).read_text())


# The rule for furniture on legs (a table, a desk): its legs alone if the underside of its top (or apron, or lowest
# shelf) is at least UNDER m off the floor, else a box. The robot's highest point walking omni5 in MuJoCo is 0.231 m
# (its arm on the body; body3d's model, 2027-01-01) and 5 cm are left for the bumps and the tilt.
ROBOT_TOP = 0.231
UNDER = ROBOT_TOP + 0.05
TABLE_RULE = f"legs if the underside is at least {UNDER:.2f} m up (the robot's top {ROBOT_TOP} m + 0.05), else a box"

# The sets of flats (FLATS, pc/teacher.sh's FLAT=): the training flats, the home among them, and the test ones,
# held out (AGENTS.md).
WORLDS = FLAT.parent
FLATS = {"train": [str(FLAT), str(WORLDS / "train")], "test": [str(WORLDS / "test")]}


def fixture_boxes(flat):
    """The boxes of the flat's fixtures (those not on legs)."""
    return [f["box"] for f in flat["fixtures"] if "box" in f]


# The posts: those behind the outline's edges (m, radius and spacing); walls and fixtures are filled with rows of posts
# at most FILL_POST in radius, as many rows as their thickness needs.
OUTLINE_POST = 0.08
FILL_POST = 0.1
# Where the map's grid for start and plates is checked (m a cell), and the robot's clearance at its start (m).
CHECK = 0.05
START_CLEAR = 0.25
# How far a tag hangs clear of the posts (m: a hair, against rounding; see hang).
TAG_CLEAR = 1e-6
# SPIDER_MAT_COVER=D (with SPIDER_MATS; the judge's mats, task-and-progress.md): a mat per MAT_AREA m² of rooms
# (chargers, rounded up, at least --foods), each anywhere the robot can lie on it in MuJoCo (MAT_CLEAR clear of the
# posts: the six legs' farthest reach from the body's centre walking omni5, 0.31 m, exp466) and reachable, and no floor
# the robot's centre can reach farther than D m of way from the nearest mat (covers); drawn again till so.
MAT_CLEAR = 0.31
COVER_TRIES = 2000
# The judge's way over the floor (floor_graph; addendum 14): the robot's centre wherever omni5's feet clear the posts
# walking straight, WAY_HALF_WIDTH m either side of its way (measured in MuJoCo: 0.227 to 0.230 across walking
# forward or back, 0.231 sideways; 0.26 to 0.27 along), not world2d's disc of RADIUS.
WAY_HALF_WIDTH = 0.235


def mat_cover():
    """SPIDER_MAT_COVER's way (m) from any floor to the nearest mat, or None (the mats as before)."""
    value = os.environ.get("SPIDER_MAT_COVER")
    return float(value) if value and os.environ.get("SPIDER_MATS") else None


def closed_doors():
    """The doors closed: SPIDER_FLAT_CLOSED's names, or only the balcony's."""
    names = os.environ.get("SPIDER_FLAT_CLOSED")
    return ("balcony",) if names is None else tuple(n for n in names.split(",") if n)


def posts(flat, closed=()):
    """Centres and radii of the posts making the flat's outline, walls, fixtures (their boxes filled, their legs as
    they are) and the doors named in closed, in that order."""
    centres, radii = [], []
    o = np.array(flat["outline"], float)
    ccw = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]) > 0
    for a, b in zip(o, np.roll(o, -1, 0)):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]]) * (1 if ccw else -1) * OUTLINE_POST
        row(centres, radii, a + out, b + out, OUTLINE_POST)
    fill(centres, radii, flat["walls"])
    for f in flat["fixtures"]:
        if "box" in f:
            fill(centres, radii, [f["box"]])
        else:
            centres.extend(np.array(p[:2], float) for p in f["posts"])
            radii.extend(float(p[2]) for p in f["posts"])
    fill(centres, radii, [d["box"] for d in flat["doors"] if d["name"] in closed])
    return np.array(centres), np.array(radii)


def owners(flat, closed=()):
    """Which solid part of the flat each post of posts(flat, closed) belongs to (the judge's obstacle: a blow counts
    once an obstacle, task-and-progress.md): the index of its box in boxes(flat, closed) (an outline's edge, a wall, a
    closed door or a fixture's box), or -1 - k for the k-th fixture on legs (a table, all its legs one)."""
    o = np.array(flat["outline"], float)
    doors = [d["box"] for d in flat["doors"] if d["name"] in closed]
    fixed = len(o) + len(flat["walls"]) + len(doors)
    out = []

    def count(add, *args):
        c, r = [], []
        add(c, r, *args)
        return len(c)

    for k, (a, b) in enumerate(zip(o, np.roll(o, -1, 0))):
        out += [k] * count(row, a, b, OUTLINE_POST)
    for k, w in enumerate(flat["walls"]):
        out += [len(o) + k] * count(fill, [w])
    boxed = 0
    for k, f in enumerate(flat["fixtures"]):
        if "box" in f:
            out += [fixed + boxed] * count(fill, [f["box"]])
            boxed += 1
        else:
            out += [-1 - k] * len(f["posts"])
    for k, d in enumerate(doors):
        out += [len(o) + len(flat["walls"]) + k] * count(fill, [d])
    return np.array(out, int)


def row(centres, radii, a, b, r):
    """Posts of radius r from a to b, overlapping, onto the lists centres and radii."""
    n = max(1, math.ceil(np.linalg.norm(b - a) / r))
    centres.extend(a + (b - a) * t for t in np.linspace(0, 1, n + 1))
    radii.extend([r] * (n + 1))


def fill(centres, radii, boxes):
    """The boxes filled with rows of posts at most FILL_POST in radius, as many rows as their thickness needs, onto the
    lists centres and radii."""
    for x0, y0, x1, y1 in boxes:
        long, short = (x1 - x0, y1 - y0) if x1 - x0 >= y1 - y0 else (y1 - y0, x1 - x0)
        rows = math.ceil(short / (2 * FILL_POST) - 1e-9)
        r = short / (2 * rows)
        for k in range(rows):
            across = r * (2 * k + 1)
            if x1 - x0 >= y1 - y0:
                row(centres, radii, np.array([x0 + min(r, long / 2), y0 + across]),
                    np.array([x1 - min(r, long / 2), y0 + across]), r)
            else:
                row(centres, radii, np.array([x0 + across, y0 + min(r, long / 2)]),
                    np.array([x0 + across, y1 - min(r, long / 2)]), r)


def swinging(flat):
    """The doors SPIDER_DOORS opens and shuts (forage2d.DOORS): all but the balcony's, which stays as
    SPIDER_FLAT_CLOSED says."""
    return [d for d in flat["doors"] if d["name"] != "balcony"]


def door_posts(flat):
    """Centres and radii of the posts of the doors that swing (swinging), shut, and which door (its index there) each
    post is of."""
    centres, radii, door = [], [], []
    for k, d in enumerate(swinging(flat)):
        fill(centres, radii, [d["box"]])
        door += [k] * (len(radii) - len(door))
    return np.array(centres).reshape(-1, 2), np.array(radii), np.array(door, int)


def clearance(points, centres, radii):
    """How far each point is from the nearest post's edge (m)."""
    best = np.full(len(points), np.inf)
    for c, r in zip(centres, radii):
        best = np.minimum(best, np.linalg.norm(points - c, axis=1) - r)
    return best


def hang(points, normals, centres, radii, front=0.15):
    """The points (tags on the walls' faces) moved out along their normals past every post their way into the room
    meets within front (m), TAG_CLEAR clear of them: a tag hangs on the first surface seen from the room. The posts
    bulge over the faces they build, by a hair where a post touches its face and by up to OUTLINE_POST at the outline's
    outer corners, and a box may stand against a wall's face; a tag there was inside or behind a post, and the camera
    never saw it."""
    out = np.zeros(len(points))
    for c, r in zip(centres, radii):
        w = points - c
        along = np.einsum("pk,pk->p", w, normals)
        across = np.einsum("pk,pk->p", w, w) - along ** 2
        reach = r + TAG_CLEAR
        leave = np.sqrt(np.maximum(reach ** 2 - across, 0.0)) - along
        out = np.where((across < reach ** 2) & (leave > 0) & (leave < front), np.maximum(out, leave), out)
    return points + out[:, None] * normals


def faces(flat, step=0.1):
    """Where a tag may hang: points along the outline's edges and the walls' faces, with the normals into the room."""
    points, normals = [], []

    def face(a, b, n):
        k = max(1, round(np.linalg.norm(b - a) / step))
        points.extend(a + (b - a) * t for t in (np.arange(k) + 0.5) / k)
        normals.extend([n] * k)

    o = np.array(flat["outline"], float)
    ccw = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]) > 0
    for a, b in zip(o, np.roll(o, -1, 0)):
        d = (b - a) / np.linalg.norm(b - a)
        face(a, b, -np.array([d[1], -d[0]]) * (1 if ccw else -1))
    for x0, y0, x1, y1 in flat["walls"]:
        face(np.array([x0, y0]), np.array([x1, y0]), np.array([0.0, -1.0]))
        face(np.array([x0, y1]), np.array([x1, y1]), np.array([0.0, 1.0]))
        face(np.array([x0, y0]), np.array([x0, y1]), np.array([-1.0, 0.0]))
        face(np.array([x1, y0]), np.array([x1, y1]), np.array([1.0, 0.0]))
    return np.array(points), np.array(normals)


def lattice(flat):
    """reachable's grid (CHECK a cell) over the flat's box: its low corner and the cells' centres."""
    o = np.array(flat["outline"], float)
    low = o.min(axis=0) - 0.2
    shape = np.ceil((o.max(axis=0) + 0.2 - low) / CHECK).astype(int)
    return low, low + (np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1) + 0.5) * CHECK


def reachable(flat, centres, radii, start, body=RADIUS, room=None):
    """The grid (CHECK a cell) over the flat's box, and which of its cells the robot's centre (body m clear of the
    posts; room: the cells' clearance, if known) can get to from start, a cell to its four neighbours."""
    from scipy import ndimage

    low, grid = lattice(flat)
    shape = grid.shape[:2]
    if room is None:
        room = clearance(grid.reshape(-1, 2), centres, radii).reshape(shape)
    free = room > body
    i, j = np.floor((np.asarray(start) - low) / CHECK).astype(int)
    if not (0 <= i < shape[0] and 0 <= j < shape[1] and free[i, j]):
        return low, grid, np.zeros(shape, bool)
    parts, _ = ndimage.label(free)
    return low, grid, parts == parts[i, j]


def arena(flat, seed, foods, closed=None, dock=0.42, apart=None):
    """One episode's flat world, the start at the origin: (half, centres, radii) as world2d.arenas' (half takes in the
    whole flat; its square's walls stay outside), and the tags' positions and their walls' normals. The robot starts at
    a random place in a room reachable from the living room with START_CLEAR around it; foods tags hang on walls at
    random, each with a wall behind it 0.2 m either way, its first 0.15 m in front clear for 0.25 m either way, and its
    plate (dock out) where the robot can reach from the start; clear of the posts (hang); at least 1.5 m apart, and
    with apart (a function of the tags and normals saying whether one is in sight of another), out of each other's
    sight where they can be. The judge's mats (SPIDER_MAT_COVER) keep their rule instead, apart unused: drawn one by
    one (mat_draw), 1.5 m apart and out of each other's sight (screens), and with the chairs in every floor the robot
    can get to from the start within the way of one (final_cover); a draw that breaks it is drawn again, and none
    found in COVER_TRIES raises."""
    centres, radii, cells, points, normals, choices = places(flat, closed, dock)
    rng = np.random.default_rng([seed, 17])
    start = cells[rng.integers(len(cells))]
    cover = mat_cover()
    if cover is not None:
        # The judge's mats (MAT_CLEAR): any reachable floor the robot can lie on, covering the flat (covers).
        points, choices, graph = floor_graph(flat, closed)
        angle = np.random.default_rng([seed, 17, 2]).uniform(-math.pi, math.pi, len(points))
        normals = np.stack([np.cos(angle), np.sin(angle)], -1)
    elif os.environ.get("SPIDER_MATS"):
        # Mats on the floor instead (forage2d.MATS): any cell a start may be in (reachable, its posts farther than
        # --plate-clear, so none is taken away), the normals at random (a round mat has no face; the brain is told the
        # line of sight instead, see forage2d.run).
        points, choices = cells, np.arange(len(cells))
        angle = np.random.default_rng([seed, 17, 2]).uniform(-math.pi, math.pi, len(cells))
        normals = np.stack([np.cos(angle), np.sin(angle)], -1)
    if cover is not None:
        screen = screens(flat, closed)
        for _ in range(COVER_TRIES):
            pick = mat_draw(rng, points, choices, foods, screen)
            if pick is None or not covers(graph, pick, cover):
                continue
            if os.environ.get("SPIDER_CHAIRS"):
                try:
                    centres, radii = chairs(flat, seed, centres, radii, cells, start, points[pick],
                                            lambda c, r: final_cover(flat, closed, (c, r), start, points[pick], cover))
                except ValueError:
                    continue
            centres = centres - start
            half = np.abs(centres).max() + 0.3
            return (half, centres, radii), points[pick] - start, normals[pick], start
        raise ValueError(f"no {foods} places for mats in the flat {cover} m of way from all its floor, 1.5 m apart and "
                         f"out of each other's sight, in arena {seed}")
    best = None
    for k in range(COVER_TRIES):
        pick = rng.choice(choices, foods, replace=False)
        p = points[pick]
        d = np.linalg.norm(p[:, None] - p[None], axis=2) + 9 * np.eye(foods)
        if d.min() < 1.5 or cover is not None and not covers(graph, pick, cover):
            continue
        best = pick
        if apart is None or not apart(points[pick], normals[pick]):
            break
    else:
        if best is not None and apart is not None:
            # Never in experiment 125's 640 arenas (4 tags) nor with experiment 129's 6 to 10, but silent it would
            # hide a world that breaks issue 35's rule (the world audit).
            print(f"note: arena {seed}: no draw of {foods} tags had them out of each other's sight, kept the last one "
                  f"1.5 m apart", file=sys.stderr)
    if best is None:
        raise ValueError(f"no {foods} places for tags in the flat" + (f" {cover} m of way from all its floor"
                                                                          if cover is not None else ""))
    if os.environ.get("SPIDER_CHAIRS"):
        plates = points[best] + (0.0 if os.environ.get("SPIDER_MATS") else dock) * normals[best]
        centres, radii = chairs(flat, seed, centres, radii, cells, start, plates)
    centres = centres - start
    half = np.abs(centres).max() + 0.3
    return (half, centres, radii), points[best] - start, normals[best], start


def start(flat, seed, closed=None):
    """Where seed's arena starts the robot (arena's start, without drawing its tags)."""
    cells = places(flat, closed)[2]
    return cells[np.random.default_rng([seed, 17]).integers(len(cells))]


_graphs, _rooms = {}, {}


def floor_graph(flat, closed=None, extra=None, origin=None):
    """The floor the robot's centre can reach walking (reachable's cells, WAY_HALF_WIDTH clear) from origin (default
    the living room), with extra posts (centres, radii: the arena's chairs) if given: the cells' centres, which of them
    a mat may be on (MAT_CLEAR clear), and the way between neighbours (m; to the 16 nearest, a diagonal step only
    between two free cells: a way on it is at most 2.7 % longer than the shortest, Dijkstra's on a grid)."""
    closed = closed_doors() if closed is None else tuple(closed)
    key = (json.dumps(flat, sort_keys=True), closed)
    if extra is None and origin is None and key in _graphs:
        return _graphs[key]
    from scipy.sparse import coo_matrix

    if key not in _rooms:
        _, grid = lattice(flat)
        _rooms[key] = clearance(grid.reshape(-1, 2), *posts(flat, closed)).reshape(grid.shape[:2])
    room = _rooms[key]
    if extra is not None:
        _, grid = lattice(flat)
        room = np.minimum(room, clearance(grid.reshape(-1, 2), *extra).reshape(room.shape))
    if origin is None:
        origin = next(r["at"] for r in flat["rooms"] if r["name"] == "living room")
    _, grid, seen = reachable(flat, None, None, origin, WAY_HALF_WIDTH, room)
    index = np.full(seen.shape, -1)
    index[seen] = np.arange(seen.sum())
    i, j = np.nonzero(seen)

    def free(a, b):
        inside = (a >= 0) & (a < seen.shape[0]) & (b >= 0) & (b < seen.shape[1])
        out = np.zeros(len(a), bool)
        out[inside] = seen[a[inside], b[inside]]
        return out

    rows, cols, ways = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
        ok = free(i + di, j + dj)
        if abs(di) + abs(dj) == 2:  # a diagonal step: both cells beside it free
            ok &= free(i + di, j) & free(i, j + dj)
        if abs(di) + abs(dj) == 3:  # a knight's step: both cells it passes between free too
            ok &= free(i + np.sign(di), j + np.sign(dj)) & free(i + di // 2 * (abs(di) == 2),
                                                                  j + dj // 2 * (abs(dj) == 2))
        rows.append(index[i[ok], j[ok]])
        cols.append(index[i[ok] + di, j[ok] + dj])
        ways.append(np.full(ok.sum(), math.hypot(di, dj) * CHECK))
    n = int(seen.sum())
    graph = coo_matrix((np.concatenate(ways), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    cells = grid[seen]
    out = cells, np.flatnonzero(room[seen] > MAT_CLEAR), graph
    if extra is None and origin is None:
        _graphs[key] = out
    return out


_screens = {}


def screens(flat, closed=None):
    """What hides one of the judge's mats from another (task-and-progress.md: not in sight of each other): the posts of
    the outline, the walls, the shut doors and the furniture standing on the floor (boxes: a wardrobe, a sofa, a bed),
    not the furniture on legs (a table) nor the chairs, which the camera sees under and between. As reachable's grid
    (its low corner, and which cells' centres are inside those posts), kept."""
    closed = closed_doors() if closed is None else tuple(closed)
    key = (json.dumps(flat, sort_keys=True), closed)
    if key not in _screens:
        centres, radii = posts(dict(flat, fixtures=[f for f in flat["fixtures"] if "box" in f]), closed)
        low, grid = lattice(flat)
        _screens[key] = low, (clearance(grid.reshape(-1, 2), centres, radii) < 0).reshape(grid.shape[:2])
    return _screens[key]


def hidden(a, points, screen):
    """Which points the straight line from a meets the screen on (screens': walls and the like at least 0.1 m thick,
    the line looked at every CHECK / 2 m or less, from its end first in x then y, so the same both ways): out of sight
    from a."""
    low, solid = screen
    a = np.broadcast_to(np.asarray(a, float), points.shape)
    swap = (points[:, 0] < a[:, 0]) | (points[:, 0] == a[:, 0]) & (points[:, 1] < a[:, 1])
    first, last = np.where(swap[:, None], points, a), np.where(swap[:, None], a, points)
    v = last - first
    steps = np.maximum(1, np.ceil(np.linalg.norm(v, axis=1) / (CHECK / 2))).astype(int)
    t = np.minimum(np.arange(steps.max(initial=1) + 1)[None] / steps[:, None], 1.0)
    index = np.floor((first[:, None] + t[..., None] * v[:, None] - low) / CHECK).astype(int)
    index = np.clip(index, 0, np.array(solid.shape) - 1)
    return solid[index[..., 0], index[..., 1]].any(axis=1)


def mat_draw(rng, points, choices, foods, screen):
    """foods of the choices (indices into points) drawn one by one, each 1.5 m from and out of sight (hidden, by the
    screen's posts) of those before, or None where none is left."""
    pick, left = [], np.asarray(choices)
    for _ in range(foods):
        if not len(left):
            return None
        k = left[rng.integers(len(left))]
        pick.append(k)
        left = left[np.linalg.norm(points[left] - points[k], axis=1) >= 1.5]
        left = left[hidden(points[k], points[left], screen)]
    return np.array(pick)


def final_cover(flat, closed, legs, start, mats, way):
    """Whether, with the arena's chairs (legs: centres, radii) in, every floor the robot can get to from start is at
    most way (m) of way from one of the mats, and each mat is on it (floor_graph's, the judge's final geometry)."""
    cells, _, graph = floor_graph(flat, closed, legs, start)
    if not len(cells):
        return False
    at = np.floor((mats - cells.min(axis=0)) / CHECK + 0.5).astype(int)
    index = {tuple(k): n for n, k in enumerate(np.floor((cells - cells.min(axis=0)) / CHECK + 0.5).astype(int))}
    found = [index.get(tuple(k)) for k in at]
    return None not in found and covers(graph, found, way)


def mat_ways(graph, mats, limit=np.inf):
    """The way (m) from each of floor_graph's cells to the nearest of the mats (indices of its cells), inf past
    limit."""
    from scipy.sparse.csgraph import dijkstra

    return dijkstra(graph, directed=False, indices=np.asarray(mats), min_only=True, limit=limit)


def covers(graph, mats, way):
    """Whether every cell of floor_graph's is at most way (m) from one of the mats."""
    return bool(np.isfinite(mat_ways(graph, mats, way)).all())


# SPIDER_CHAIRS=N[,SIDE,LEG]: N chairs in each arena, each four legs LEG m in radius at the corners of a square SIDE m
# across (default 0.40 and 0.015, a dining chair's), turned at random: thin things the camera's rays pass between
# (exp262's robot walked into them; exp263) and the robot (2 RADIUS across) does not fit between. Each stands where
# a start may be, CHAIR_CLEAR from the start and the plates, its legs clear of the posts, and every plate still
# reachable from the start; drawn again (CHAIR_TRIES at most) till so.
CHAIR_SIDE, CHAIR_LEG = 0.40, 0.015
CHAIR_CLEAR = 0.7
CHAIR_TRIES = 30


def chairs(flat, seed, centres, radii, cells, start, plates, accept=None):
    """centres and radii (the flat's frame) with SPIDER_CHAIRS's chairs' legs added (see CHAIR_SIDE); with accept (a
    function of the legs' centres and radii, the judge's final_cover), only chairs it keeps."""
    given = [float(v) for v in os.environ["SPIDER_CHAIRS"].split(",")]
    count = int(given[0])
    side, leg = (given[1:3] + [CHAIR_SIDE, CHAIR_LEG][len(given) - 1:])[:2]
    rng = np.random.default_rng([seed, 17, 3])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2
    keep = np.linalg.norm(cells - start, axis=1) > CHAIR_CLEAR
    keep &= (np.linalg.norm(cells[:, None] - plates[None], axis=2) > CHAIR_CLEAR).all(axis=1)
    where = cells[keep]
    for _ in range(CHAIR_TRIES):
        legs = []
        for at in where[rng.choice(len(where), count, replace=False)] if count and len(where) >= count else []:
            a = rng.uniform(0, math.pi / 2)
            turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            legs.extend(at + corners @ turn.T)
        legs = np.array(legs).reshape(-1, 2)
        if len(legs) and clearance(legs, centres, radii).min() < leg + 0.02:
            continue
        c, r = np.concatenate([centres, legs]), np.concatenate([radii, np.full(len(legs), leg)])
        if accept is not None:
            if accept(legs, np.full(len(legs), leg)):
                return c, r
            continue
        low, _, seen = reachable(flat, c, r, start)
        index = np.floor((plates - low) / CHECK).astype(int)
        if seen[index[:, 0], index[:, 1]].all():
            return c, r
    raise ValueError(f"no place for {count} chairs in arena {seed} that leaves every plate reachable")


_places = {}


def places(flat, closed=None, dock=0.42):
    """What arena draws from, the same for every episode with these doors closed (kept: building it takes most of
    a second): the posts' centres and radii, the cells a start may be in, the walls' points and normals, and which of
    those points a tag may hang at."""
    closed = closed_doors() if closed is None else tuple(closed)
    key = (json.dumps(flat, sort_keys=True), closed, dock)
    if key in _places:
        return _places[key]
    centres, radii = posts(flat, closed)
    living = next(r["at"] for r in flat["rooms"] if r["name"] == "living room")
    low, grid, seen = reachable(flat, centres, radii, living)
    cells = grid[seen & (clearance(grid.reshape(-1, 2), centres, radii).reshape(seen.shape) > RADIUS + START_CLEAR)]
    points, normals = faces(flat)
    side = normals[:, ::-1] * np.array([1.0, -1.0])
    ok = np.ones(len(points), bool)
    for along in (-0.2, 0.0, 0.2):
        ok &= clearance(points - 0.03 * normals + along * side, centres, radii) < 0
    for along in (-0.25, 0.0, 0.25):
        ok &= clearance(points + 0.15 * normals + along * side, centres, radii) > 0.05
    plates = points + dock * normals
    index = np.floor((plates - low) / CHECK).astype(int)
    inside = (index >= 0).all(axis=1) & (index < seen.shape).all(axis=1)
    ok &= inside & seen[np.clip(index[:, 0], 0, seen.shape[0] - 1), np.clip(index[:, 1], 0, seen.shape[1] - 1)]
    # Only after choosing the places, so every episode's draw of them stays as it was.
    points[ok] = hang(points[ok], normals[ok], centres, radii)
    _places[key] = centres, radii, cells, points, normals, np.flatnonzero(ok)
    return _places[key]


def files(paths):
    """The flats' files paths names (SPIDER_FLAT): comma-separated files, globs or folders of them, or a set's name in
    FLATS (train, test)."""
    paths = ",".join(q for p in paths.split(",") for q in FLATS.get(p, [p]))
    return sorted({f for p in paths.split(",") for f in (glob.glob(os.path.join(p, "*.json")) if os.path.isdir(p) else
                                                         glob.glob(p) if any(c in p for c in "*?[") else [p])})


def chosen(seed, count):
    """Which of count flats seed's arena is in (worlds) and whether it is mirrored."""
    rng = np.random.default_rng([seed, 43])
    k = rng.integers(count)
    return k, bool(count > 1 and rng.random() < 0.5)


def chargers(flat, foods, area=None):
    """How many chargers the flat has: foods, or with area one per area m² of its rooms (the balconies left out), at
    least foods: with area 12 every flat about as dense as the home (11.7 m² a charger; the world audit, experiment
    129). Rounded to the nearest, or up with SPIDER_MAT_COVER (the judge's: a mat per 20 m²)."""
    if area is None:
        return foods
    rooms = sum(r["area"] for r in flat["rooms"] if not r["name"].startswith("balcony"))
    if mat_cover() is not None:  # the judge's: rounded up (task-and-progress.md)
        return max(foods, math.ceil(rooms / area - 1e-9))
    return max(foods, int(np.floor(rooms / area + 0.5)))


# Where worlds puts the tags a flat lacks when another in the batch has more (m along both axes): far beyond the
# camera's reach and the plates, so none is ever seen, charged at, or the nearest to a meal (see present).
ABSENT = 1000.0


def floor_cells(flats, seed):
    """The cells a start (or a mat) may be in, in seed's arena's frame as worlds gives it (the start at the origin,
    mirrored as it is)."""
    k, mirrored = chosen(seed, len(flats))
    cells = places(flats[k])[2]
    cells = cells - cells[np.random.default_rng([seed, 17]).integers(len(cells))]
    return cells * np.array([-1.0, 1.0]) if mirrored else cells


def mat_moves(paths, seeds, tags, near, far, early, late):
    """For each seed's arena (worlds': tags (seeds, foods, 2) as it gave them) one of its mats moved by its owner (an
    episode lasts hours, a flat's owner moves a mat about weekly to monthly: one move an episode is a stress): at a time
    drawn between early and late (s) a present mat goes to a cell a start may be in, near to far (m) from where it was
    and 1.5 m from the other mats (arena's rule). (time, which, where) or None if no cell fits."""
    flats = [load(f) for f in files(paths)]
    out = []
    for i, seed in enumerate(seeds):
        cells = floor_cells(flats, seed)
        rng = np.random.default_rng([seed, 101])
        when = rng.uniform(early, late)
        mats = np.flatnonzero(present(tags[i]))
        which = rng.choice(mats)
        d = np.linalg.norm(cells - tags[i, which], axis=1)
        others = tags[i, mats[mats != which]]
        apart = np.linalg.norm(cells[:, None] - others[None], axis=2).min(axis=1) if len(others) else np.full(len(d), 9.0)
        ok = np.flatnonzero((d >= near) & (d <= far) & (apart >= 1.5))
        out.append((when, which, cells[rng.choice(ok)]) if len(ok) else None)
    return out


def present(tags):
    """Which of worlds' tags (..., 2) are in their flat: the rest stand at ABSENT, padding."""
    return np.abs(tags).max(axis=-1) < ABSENT / 2


def worlds(paths, seeds, foods, apart=None, area=None, doors=False):
    """Each seed's arena (arena) in one of the flats (paths, see files) at random, mirrored at random if there are
    several (with one, the flat is the test: as it is), as forage2d.world gives them: ((half, centres, radii), tags,
    normals), the posts padded with absent ones (radius 0) to the most. Turning a flat is not needed: the robot starts
    facing any way. Each flat has foods chargers, or with area its own count (chargers): the tags are then padded to
    the most with absent ones at ABSENT (present tells them apart), and an arena's tags are those it would have alone.
    With doors (forage2d.DOORS), the doors that swing (swinging) are placed open, every one but the balcony's (closed
    as SPIDER_FLAT_CLOSED says): each start and plate is then where it would be with only the balcony's closed, reached
    with the doors open. Their posts follow the flat's, shut, and a fourth item says which door each post is of (-1:
    none)."""
    flats = [load(f) for f in files(paths)]
    counts = [chargers(f, foods, area) for f in flats]
    closed = tuple(n for n in closed_doors() if n == "balcony") if doors else None
    each = []
    for seed in seeds:
        k, mirrored = chosen(seed, len(flats))
        (half, centres, radii), tags, normals, start = arena(flats[k], seed, counts[k], closed, apart=apart)
        if os.environ.get("SPIDER_MATS_KEEP"):
            # Only the mats nearest the start (straight) are left, the rest taken away (exp466's one-mat check).
            keep = np.sort(np.argsort(np.linalg.norm(tags, axis=1))[:int(os.environ["SPIDER_MATS_KEEP"])])
            tags, normals = tags[keep], normals[keep]
        door = np.full(len(radii), -1)
        if doors:
            c, r, d = door_posts(flats[k])
            centres, radii, door = (np.concatenate(v) for v in ((centres, c - start), (radii, r), (door, d)))
        if mirrored:
            flip = np.array([-1.0, 1.0])
            centres, tags, normals = centres * flip, tags * flip, normals * flip
        each.append(((half, centres, radii), tags, normals, door))
    width = max(len(a[0][1]) for a in each)
    half = np.array([a[0][0] for a in each])
    centres = np.stack([np.pad(a[0][1], ((0, width - len(a[0][1])), (0, 0))) for a in each])
    radii = np.stack([np.pad(a[0][2], (0, width - len(a[0][2]))) for a in each])
    most = max(len(a[1]) for a in each)
    tags = np.stack([np.concatenate([a[1], np.full((most - len(a[1]), 2), ABSENT)]) for a in each])
    normals = np.stack([np.concatenate([a[2], np.tile([1.0, 0.0], (most - len(a[2]), 1))]) for a in each])
    if doors:
        door = np.stack([np.pad(a[3], (0, width - len(a[3])), constant_values=-1) for a in each])
        return (half, centres, radii), tags, normals, door
    return (half, centres, radii), tags, normals


def boxes(flat, closed=None, wall=0.1):
    """The flat's solid parts as rectangles [cx, cy, hx, hy, angle] for MuJoCo (the centre, half sides, the turn of
    the first side from x in radians), and which are fixtures: the outline's edges (wall thick, outside the floor,
    turned with a slanted edge, the strip the sensors' posts stand in), the walls, the closed doors and the fixtures'
    boxes (legs are posts, cylinders there)."""
    closed = closed_doors() if closed is None else closed
    o = np.array(flat["outline"], float)
    ccw = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]) > 0
    solid = []
    for a, b in zip(o, np.roll(o, -1, 0)):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]]) * (1 if ccw else -1) * wall
        centre = (a + b + out) / 2
        solid.append([*centre, np.linalg.norm(b - a) / 2, wall / 2, math.atan2(d[1], d[0])])
    axis = flat["walls"] + [d["box"] for d in flat["doors"] if d["name"] in closed]
    fixtures = fixture_boxes(flat)
    solid += [[(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0] for x0, y0, x1, y1 in axis + fixtures]
    return solid, [False] * (len(o) + len(axis)) + [True] * len(fixtures)


def draw(flat, png, scale=100, closed=()):
    """flat drawn to png, scale pixels a metre; the doors named in closed drawn shut."""
    xs, ys = zip(*flat["outline"])
    left, bottom, margin = min(xs), min(ys), 0.3
    width, height = max(xs) - left + 2 * margin, max(ys) - bottom + 2 * margin
    image = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    pen = ImageDraw.Draw(image)

    def at(x, y):
        return (x - left + margin) * scale, (height - (y - bottom + margin)) * scale

    def box(b, fill):
        (x0, y0), (x1, y1) = at(b[0], b[3]), at(b[2], b[1])
        pen.rectangle((x0, y0, x1, y1), fill=fill)

    pen.rectangle((0, 0, *image.size), fill=(60, 60, 60))
    pen.polygon([at(x, y) for x, y in flat["outline"]], fill="white")
    for k in range(round(width) + 1):
        pen.line((*at(left + k, bottom - margin), *at(left + k, bottom + height)), fill=(225, 225, 225))
    for k in range(round(height) + 1):
        pen.line((*at(left - margin, bottom + k), *at(left + width, bottom + k)), fill=(225, 225, 225))
    for wall in flat["walls"]:
        box(wall, (60, 60, 60))
    for fixture in flat["fixtures"]:
        colour = (205, 140, 80) if fixture.get("furniture") else (170, 150, 120)
        if "box" in fixture:
            box(fixture["box"], colour)
        else:
            for x, y, r in fixture["posts"]:
                (x0, y0), (x1, y1) = at(x - r, y + r), at(x + r, y - r)
                pen.ellipse((x0, y0, x1, y1), fill=colour)
    for door in flat["doors"]:
        box(door["box"], (60, 60, 60) if door["name"] in closed else (120, 200, 120))
    for room in flat["rooms"]:
        pen.text(at(*room["at"]), f"{room['name']}\n{room['area']} m2", fill="black", anchor="mm", align="center")
    image.save(png)


def rooms_reached(flat):
    """For each room (its "at" and what lies inside its walls and shut doors, the furniture left out), the floor (m²)
    without the furniture and with it: the robot's centre can get to from the living room ("reach", the doors as
    closed_doors says), and a start or a mat may be on (places, START_CLEAR clear). A room furniture cuts off, or a
    doorway it blocks, shows 0 reach; a room it fills may keep its reach and lose its starts (a bedroom with its
    bed)."""
    bare = dict(flat, fixtures=[f for f in flat["fixtures"] if not f.get("furniture")])
    shut = posts(bare, [d["name"] for d in flat["doors"]])
    living = next(r["at"] for r in flat["rooms"] if r["name"] == "living room")
    seen = {id(f): reachable(f, *posts(f, closed_doors()), living) for f in (bare, flat)}
    out = {}
    for room in flat["rooms"]:
        low, _, inside = reachable(flat, *shut, room["at"])
        counts = {}
        for key, f in (("bare", bare), ("furnished", flat)):
            cells = places(f)[2]
            index = np.floor((cells - low) / CHECK).astype(int)
            counts[key + " starts"] = inside[index[:, 0], index[:, 1]].sum() * CHECK ** 2
            counts[key + " reach"] = (inside & seen[id(f)][2]).sum() * CHECK ** 2
        out[room["name"]] = counts
    return out


def check(path, arenas=16, first=2000100):
    """The flat at path checked as the judge places it (mats, SPIDER_CHAIRS=4, a mat per 20 m² and at least 2, all
    its floor within 8 m of way of one with the chairs in, out of each other's sight): the floor left to starts in each room
    (rooms_reached), and arenas arenas drawn from first; raises if a room lost all its floor or an arena cannot be
    placed (flat.arena's and chairs' errors)."""
    f = load(path)
    for name, c in rooms_reached(f).items():
        print(f"{path}: {name}: reach {c['furnished reach']:.1f} of {c['bare reach']:.1f} m2, free for starts and mats"
              f" {c['furnished starts']:.1f} of {c['bare starts']:.1f} m2")
        if c["bare reach"] > 0 and c["furnished reach"] == 0:
            raise ValueError(f"{path}: the furniture cuts {name} off")
    saved = {k: os.environ.get(k) for k in ("SPIDER_MATS", "SPIDER_CHAIRS", "SPIDER_MAT_COVER")}
    os.environ.update(SPIDER_MATS="1", SPIDER_CHAIRS="4", SPIDER_MAT_COVER="8")
    try:
        _, tags, _ = worlds(path, list(range(first, first + arenas)), 2, area=20.0)
    finally:
        for k, v in saved.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    print(f"{path}: {arenas} arenas from {first} placed, {present(tags[0]).sum()} mats each")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flat", nargs="?", default=str(FLAT), help="the flat's file (default the home)")
    parser.add_argument("--png", default=None, help="draw it here (default flat.png unless --check)")
    parser.add_argument("--scale", type=float, default=100, help="pixels a metre")
    parser.add_argument("--closed", nargs="*", default=(), help="doors drawn shut")
    parser.add_argument("--check", type=int, default=0, metavar="ARENAS",
                        help="check the starts and mats in this many of the judge's arenas (check)")
    args = parser.parse_args()
    if args.check:
        check(args.flat, args.check)
    if args.png or not args.check:
        draw(load(args.flat), args.png or "flat.png", args.scale, args.closed)


if __name__ == "__main__":
    main()
