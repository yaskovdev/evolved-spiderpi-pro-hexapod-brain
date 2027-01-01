"""Furniture for the flats (worlds/flat.json, worlds/train, worlds/test): the same rules and sizes for every flat, so
that the training and the test flats are furnished alike and no one chose the test's furniture by eye.

    python -m spider.furnish FLAT... [--dry]

Replaces each flat's furniture (its fixtures marked "furniture"; the built-in ones stay) and writes the file back. Each
room gets what its name says it is for (PLAN), each piece drawn at random (seeded by the flat's walls, so a flat is
furnished the same every time) among the places it fits: against a wall (a bed's head, a sofa's back), a dining table
free, with room for its chairs; none in a door's way (DOOR_CLEAR in front of it) or KITCHEN_CLEAR of the kitchen, none cutting a room
off or narrowing the way between rooms below the robot's width. Sizes are SIZES'; tables and desks are their legs (the
robot fits under them: flat.TABLE_RULE), the rest boxes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from spider import flat
from spider.world2d import RADIUS

# Each piece: width along the wall it stands against (or the long side), depth, and whether it is on legs the robot
# fits under (flat.TABLE_RULE; the underside's height in the comment). Sizes are common catalogue sizes (IKEA's, 2026).
SIZES = {
    "double bed": (1.70, 2.10, False),  # a frame for a 160 x 200 cm mattress (IKEA's: 1.66-1.77 x 2.06-2.11 m)
    "single bed": (1.00, 2.08, False),  # for a 90 x 200 cm mattress; both beds 0.15-0.25 m clear underneath: a box
    "bedside table": (0.45, 0.40, False),
    "wardrobe": (1.00, 0.60, False),  # IKEA PAX, 100 x 58 cm, standing on the floor
    "wide wardrobe": (1.50, 0.60, False),  # two PAX frames, 50 + 100 cm
    "chest of drawers": (0.80, 0.48, False),  # IKEA MALM, 80 x 48 cm
    "bookcase": (0.80, 0.28, False),  # IKEA BILLY, 80 x 28 cm
    "sofa": (2.28, 0.95, False),  # three seats, IKEA KIVIK 228 x 95 cm; a few cm clear underneath: a box
    "small sofa": (1.90, 0.95, False),  # two seats
    "armchair": (0.85, 0.85, False),
    "TV stand": (1.60, 0.40, False),  # IKEA BESTA, 120-180 x 40 cm, on the floor
    "shoe cabinet": (0.90, 0.30, False),  # IKEA HEMNES, 89 x 30 cm
    "coffee table": (0.90, 0.55, True),  # 45 cm high, a 3 cm top, no shelf: 0.42 m clear
    "desk": (1.20, 0.60, True),  # 74 cm high, 0.70 m clear
    "dining table": (1.40, 0.80, True),  # four seats, 75 cm high, 0.65 m clear under its apron
    "small dining table": (1.20, 0.75, True),
}
# A table's legs: radius (a 4-5 cm square leg) and their centres' inset from the top's edges (m). Not flat.CHAIR_LEG's
# radius, which legs_deaths takes for a chair.
LEG, LEG_INSET = 0.025, 0.06
# Kept free (m): in front of a door and behind it (DOOR_SIDE beside it), in front of the kitchen's counters, between a sofa and its coffee table,
# round a dining table for its chairs.
DOOR_CLEAR = 0.8
DOOR_SIDE = 0.1
KITCHEN_CLEAR = 0.9
COFFEE_GAP = 0.40
CHAIRS_ROOM = 0.60
KITCHEN = ("kitchen", "fridge", "oven", "tall kitchen")
# The share of a room's floor the robot can get to (its centre, from the living room) that the furniture must leave.
KEEP = 0.25
# The grid the places are searched on (m a cell).
CELL = 0.05


def plan(flat_):
    """What each room gets, by its name: (room, [pieces in the order placed]). A piece is a SIZES name, or a group:
    ("sofa", "coffee table", "TV stand") a sofa with its coffee table in front and the TV stand facing it, ("bed",
    kind) a bed with bedside tables at its head."""
    rooms = [r["name"] for r in flat_["rooms"]]
    kitchen = "kitchen" in rooms
    bedrooms = [r for r in rooms if r.startswith("bedroom")]
    out = []
    for r in flat_["rooms"]:
        name, area = r["name"], r["area"]
        if name == "living room":
            big = area >= 20 and bedrooms
            pieces = [("sofa group", "sofa" if big else "small sofa")]
            if not kitchen:
                pieces.append("dining table" if big else "small dining table")
            pieces.append("bookcase")
            if area >= 25:
                pieces.append("armchair")
            if not bedrooms:
                # A flat of one room: it sleeps there too, the smaller sofa and table.
                pieces = [("bed group", "double bed", 1), "wardrobe"] + pieces
        elif name == "kitchen":
            pieces = ["small dining table"]
        elif name == "bedroom":
            pieces = [("bed group", "double bed", 2), "wide wardrobe" if area >= 12 else "wardrobe"]
            if area >= 12:
                pieces.append("chest of drawers")
        elif name.startswith("bedroom"):
            pieces = [("bed group", "single bed", 1), "wardrobe", "desk"]
        elif name == "hall":
            pieces = ["shoe cabinet"] + (["wardrobe"] if area >= 7 else [])
        elif name == "wardrobe":
            pieces = ["wardrobe", "wardrobe"]
        else:
            pieces = []
        out.append((r, pieces))
    return out


class Room:
    """The grid of a flat: which cells are solid (its outline's outside, walls, fixtures, doors), which room each free
    cell is in (the nearest room's "at" by the way round the walls, the doors shut), and what is placed so far."""

    def __init__(self, f):
        self.flat = f
        o = np.array(f["outline"], float)
        self.low = o.min(axis=0) - 0.3
        self.shape = tuple(np.ceil((o.max(axis=0) + 0.3 - self.low) / CELL).astype(int))
        centre = self.low + (np.stack(np.meshgrid(*map(np.arange, self.shape), indexing="ij"), -1) + 0.5) * CELL
        from matplotlib.path import Path as Polygon
        inside = Polygon(o).contains_points(centre.reshape(-1, 2)).reshape(self.shape)
        self.solid = ~inside
        for b in f["walls"] + flat.fixture_boxes(f):
            self.solid |= self.mask(b)
        self.doors = [d["box"] for d in f["doors"]]
        shut = self.solid.copy()
        for b in self.doors:
            shut |= self.mask(b)
        self.kitchen = np.zeros(self.shape, bool)
        for x in f["fixtures"]:
            if "box" in x and not x.get("furniture") and any(k in x["name"] for k in KITCHEN):
                self.kitchen |= self.mask(x["box"])
        self.room = self.rooms(shut)
        self.taken = np.zeros(self.shape, bool)  # placed pieces' footprints (a table's with its chairs' room)
        self.blocks = np.zeros(self.shape, bool)  # what the robot cannot pass: boxes and, of tables, the legs

    def cells(self, box):
        """The index ranges of the cells whose centres are in box."""
        i0, j0 = np.ceil((np.array(box[:2]) - self.low) / CELL - 0.5 - 1e-9).astype(int)
        i1, j1 = np.floor((np.array(box[2:]) - self.low) / CELL - 0.5 + 1e-9).astype(int)
        return max(i0, 0), max(j0, 0), min(i1 + 1, self.shape[0]), min(j1 + 1, self.shape[1])

    def mask(self, box):
        m = np.zeros(self.shape, bool)
        i0, j0, i1, j1 = self.cells(box)
        m[i0:i1, j0:j1] = True
        return m

    def rooms(self, shut):
        """Each free cell's room (index into flat's rooms, -1 solid): a breadth-first search from every room's "at" at
        once."""
        label = np.full(self.shape, -1)
        front = []
        for k, r in enumerate(self.flat["rooms"]):
            ij = tuple(np.floor((np.array(r["at"]) - self.low) / CELL).astype(int))
            if not shut[ij]:
                label[ij] = k
                front.append(ij)
        while front:
            nxt = []
            for i, j in front:
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < self.shape[0] and 0 <= b < self.shape[1] and label[a, b] < 0 and not shut[a, b]:
                        label[a, b] = label[i, j]
                        nxt.append((a, b))
            front = nxt
        return label

    def passable(self):
        """Which cells the robot's centre may be on: RADIUS clear of anything solid, the doors open but the
        balcony's."""
        solid = self.solid | self.blocks
        for d in self.flat["doors"]:
            if d["name"] in flat.closed_doors():
                solid |= self.mask(d["box"])
        return ndimage.distance_transform_edt(~solid) * CELL > RADIUS

    def at(self):
        """Whether the robot may stand at the living room's "at" (flat.places starts from it)."""
        ok = self.passable()
        return np.array([r["name"] == "living room" and ok[tuple(np.floor((np.array(r["at"]) - self.low) / CELL).astype(int))]
                         for r in self.flat["rooms"]])

    def reached(self):
        """How many passable cells of each room the robot can get to from the living room."""
        ok = self.passable()
        parts, _ = ndimage.label(ok)
        living = next(k for k, r in enumerate(self.flat["rooms"]) if r["name"] == "living room")
        ij = tuple(np.floor((np.array(self.flat["rooms"][living]["at"]) - self.low) / CELL).astype(int))
        if not ok[ij]:
            near = np.argwhere(ok & (self.room == living))
            ij = tuple(near[np.argmin(np.abs(near - np.array(ij)).sum(axis=1))])
        mine = parts == parts[ij]
        return np.array([(mine & (self.room == k)).sum() for k in range(len(self.flat["rooms"]))])


def legs(box):
    x0, y0, x1, y1 = box
    a, b = LEG_INSET, LEG_INSET
    return [[round(x, 3), round(y, 3), LEG] for x in (x0 + a, x1 - a) for y in (y0 + b, y1 - b)]


def rect(x, y, w, d, back):
    """The box of a piece w wide and d deep whose back's middle is at (x, y), its back to the side back (0 -x, 1 +x,
    2 -y, 3 +y)."""
    if back == 0:
        return [x, y - w / 2, x + d, y + w / 2]
    if back == 1:
        return [x - d, y - w / 2, x, y + w / 2]
    if back == 2:
        return [x - w / 2, y, x + w / 2, y + d]
    return [x - w / 2, y - d, x + w / 2, y]


def door_way(d):
    """The floor kept free at a door: DOOR_CLEAR either way across its wall, DOOR_SIDE along it."""
    x0, y0, x1, y1 = d
    across, along = (DOOR_CLEAR, DOOR_SIDE) if x1 - x0 < y1 - y0 else (DOOR_SIDE, DOOR_CLEAR)
    return [x0 - across, y0 - along, x1 + across, y1 + along]


def grow(box, by):
    return [box[0] - by, box[1] - by, box[2] + by, box[3] + by]


class Furnisher:
    def __init__(self, f, rng):
        self.grid = Room(f)
        self.flat = f
        self.rng = rng
        self.pieces = []
        self.where = []  # each piece's room
        self.before = self.grid.reached()
        self.at_before = self.grid.at()
        self.skipped = []

    def fits(self, box, k, kitchen=KITCHEN_CLEAR):
        """Whether box lies on room k's free floor, nothing placed on it, DOOR_CLEAR from the doors and kitchen from
        the kitchen's counters."""
        g = self.grid
        i0, j0, i1, j1 = g.cells(box)
        if i1 <= i0 or j1 <= j0 or i0 == 0 or j0 == 0 or i1 >= g.shape[0] or j1 >= g.shape[1]:
            return False
        if not (g.room[i0:i1, j0:j1] == k).all() or g.taken[i0:i1, j0:j1].any():
            return False
        for d in g.doors:
            if overlap(box, door_way(d)):
                return False
        a0, b0, a1, b1 = g.cells(grow(box, kitchen))
        return not g.kitchen[a0:a1, b0:b1].any()

    def against(self, box, back):
        """Whether the piece's back (side back of box) stands against something solid (a wall, a fixture) along
        its whole width."""
        g = self.grid
        x0, y0, x1, y1 = box
        strip = {0: [x0 - 2 * CELL, y0, x0 - 0.001, y1], 1: [x1 + 0.001, y0, x1 + 2 * CELL, y1],
                 2: [x0, y0 - 2 * CELL, x1, y0 - 0.001], 3: [x0, y1 + 0.001, x1, y1 + 2 * CELL]}[back]
        i0, j0, i1, j1 = g.cells(strip)
        s = g.solid[i0:i1, j0:j1]
        return s.size > 0 and s.any(axis=0 if back < 2 else 1).mean() >= 0.95

    def wall_places(self, k, w, d):
        """Every (box, back) of a piece w by d against a wall of room k, on the grid."""
        g = self.grid
        out = []
        near = ndimage.binary_dilation(g.solid, iterations=2)
        for i, j in np.argwhere((g.room == k) & near):
            x, y = g.low + (np.array([i, j]) + 0.5) * CELL
            for back in range(4):
                bx = x - CELL / 2 if back == 0 else x + CELL / 2 if back == 1 else x
                by = y - CELL / 2 if back == 2 else y + CELL / 2 if back == 3 else y
                box = rect(bx, by, w, d, back)
                if self.against(box, back) and self.fits(box, k):
                    out.append((box, back))
        return out

    def free_places(self, k, w, d, room_round):
        """Every box w by d (either way round) in room k with room_round free round it (a table and its chairs), the
        nearest the kitchen first (a dining table stands by it)."""
        g = self.grid
        out = []
        for i, j in np.argwhere(g.room == k)[::2]:
            x, y = g.low + (np.array([i, j]) + 0.5) * CELL
            for a, b in ((w, d), (d, w)):
                box = [x - a / 2, y - b / 2, x + a / 2, y + b / 2]
                if self.fits(grow(box, room_round), k, 0.0):
                    out.append(box)
        if self.grid.kitchen.any() and out:
            kitchen = self.grid.low + (np.argwhere(self.grid.kitchen) + 0.5) * CELL
            far = [np.min(np.abs(kitchen - [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]).max(axis=1)) for b in out]
            out = [out[n] for n in np.argsort(far, kind="stable")]
        return out

    def put(self, name, box, on_legs, keep_round=0.0):
        """Places the piece if the robot can still get everywhere it could (no room loses its way in); True if so."""
        g = self.grid
        blocks = np.zeros(g.shape, bool)
        if on_legs:
            for x, y, r in legs(box):
                blocks |= g.mask([x - r, y - r, x + r, y + r]) | g.mask([x - CELL / 2, y - CELL / 2, x + CELL / 2,
                                                                          y + CELL / 2])
        else:
            blocks = g.mask(box)
        saved = g.blocks
        g.blocks = g.blocks | blocks
        now = g.reached()
        if ((self.before > 0) & ((now == 0) | (now < KEEP * self.before))).any() or (self.at_before & ~g.at()).any():
            g.blocks = saved
            return False
        g.taken |= g.mask(grow(box, keep_round))
        entry = {"name": name, "furniture": True}
        box = [round(v, 3) for v in box]
        if on_legs:
            entry["posts"] = legs(box)
        else:
            entry["box"] = box
        self.pieces.append(entry)
        self.where.append(self.grid.room[tuple(np.floor(((np.array(box[:2]) + box[2:]) / 2 - g.low) / CELL).astype(int))])
        return True

    def one(self, k, name, choices=None):
        w, d, on_legs = SIZES[name]
        places = self.wall_places(k, w, d) if choices is None else choices
        for n in self.rng.permutation(len(places)):
            box, back = places[n]
            if self.put(name, box, on_legs):
                return box, back
        return None

    def room(self, k, pieces):
        for piece in pieces:
            if isinstance(piece, tuple) and piece[0] == "sofa group":
                # The smaller sofa where the bigger does not fit.
                if not self.sofa(k, piece[1]) and (piece[1] == "small sofa" or not self.sofa(k, "small sofa")):
                    self.skipped.append((self.flat["rooms"][k]["name"], piece[1]))
            elif isinstance(piece, tuple) and piece[0] == "bed group":
                # A single bed where a double does not fit.
                if not self.bed(k, piece[1], piece[2]) and (piece[1] == "single bed" or
                                                             not self.bed(k, "single bed", piece[2])):
                    self.skipped.append((self.flat["rooms"][k]["name"], piece[1]))
            elif piece in ("dining table", "small dining table"):
                # The smaller table where the bigger does not fit.
                if not self.table(k, piece) and (piece == "small dining table" or not self.table(k, "small dining table")):
                    self.skipped.append((self.flat["rooms"][k]["name"], piece))
            elif self.one(k, piece) is None:
                self.skipped.append((self.flat["rooms"][k]["name"], piece))

    def table(self, k, kind):
        """A dining table free, with CHAIRS_ROOM round it, at random among the places nearest the kitchen; True if
        placed."""
        w, d, _ = SIZES[kind]
        places = self.free_places(k, w, d, CHAIRS_ROOM)
        return any(self.put(kind, places[n], True, CHAIRS_ROOM) for n in self.rng.permutation(min(len(places), 40)))

    def bed(self, k, kind, tables):
        """A bed, its head (a short side) against a wall, with up to tables bedside tables at its head; True if
        placed."""
        w, d, _ = SIZES[kind]
        tw, td, _ = SIZES["bedside table"]
        places = self.wall_places(k, w, d)
        # Prefer places with room for the bedside tables beside the head; a single bed, in a corner (a long side
        # against a wall too).
        self.rng.shuffle(places)
        scored = sorted(places, key=lambda p: -(self.sides(k, p, tw, td, tables) if tables > 1 else
                                                  2 * self.cornered(p) + self.sides(k, p, tw, td, tables)))
        for box, back in scored:
            if self.put(kind, box, False):
                for side in self.side_boxes(box, back, tw, td)[:max(tables, 0)]:
                    if self.fits(side, k) and self.against(side, back):
                        self.put("bedside table", side, False)
                return True
        return False

    def side_boxes(self, box, back, tw, td):
        x0, y0, x1, y1 = box
        g = 0.02
        if back in (0, 1):
            x = x0 if back == 0 else x1 - td
            return [[x, y1 + g, x + td, y1 + g + tw], [x, y0 - g - tw, x + td, y0 - g]]
        y = y0 if back == 2 else y1 - td
        return [[x1 + g, y, x1 + g + tw, y + td], [x0 - g - tw, y, x0 - g, y + td]]

    def cornered(self, place):
        """Whether a long side of the bed at place stands against a wall too."""
        box, back = place
        return any(self.against(box, side) for side in ((2, 3) if back < 2 else (0, 1)))

    def sides(self, k, place, tw, td, tables):
        box, back = place
        return sum(self.fits(s, k) and self.against(s, back) for s in self.side_boxes(box, back, tw, td)[:tables])

    def sofa(self, k, kind):
        """A sofa against a wall, a coffee table COFFEE_GAP in front of it, and a TV stand against the wall it
        faces if one is in reach (at most 4 m), all or the sofa alone; True if placed."""
        w, d, _ = SIZES[kind]
        cw, cd, _ = SIZES["coffee table"]
        tv = SIZES["TV stand"]
        places = self.wall_places(k, w, d)
        tvs = self.wall_places(k, tv[0], tv[1])
        for n in self.rng.permutation(len(places)):
            box, back = places[n]
            out = [0, 1, 2, 3][back ^ 1]  # the way it faces: away from its back
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            front = {0: box[2], 1: box[0], 2: box[3], 3: box[1]}[back]
            sign = 1 if back in (0, 2) else -1
            if back < 2:
                table = rect(front + sign * COFFEE_GAP, cy, cw, cd, back)
            else:
                table = rect(cx, front + sign * COFFEE_GAP, cw, cd, back)
            if not self.fits(table, k) or not self.fits(box, k):
                continue
            facing = [(b, bk) for b, bk in tvs if bk == out and self.across(box, back, b) and not overlap(b, grow(box, 0.3))
                      and not overlap(b, grow(table, 0.6))]
            if not self.put(kind, box, False, 0.0):
                continue
            self.put("coffee table", table, True, 0.3)
            for m in self.rng.permutation(len(facing)):
                if self.fits(facing[m][0], k) and self.put("TV stand", facing[m][0], False):
                    break
            return True
        return False

    @staticmethod
    def across(sofa, back, tv):
        """Whether tv stands facing the sofa: in front of it, its middle within the sofa's width, at most 4 m off."""
        if back < 2:
            sx, tx = (sofa[0] + sofa[2]) / 2, (tv[0] + tv[2]) / 2
            mid, lo, hi = (tv[1] + tv[3]) / 2, sofa[1], sofa[3]
        else:
            sx, tx = (sofa[1] + sofa[3]) / 2, (tv[1] + tv[3]) / 2
            mid, lo, hi = (tv[0] + tv[2]) / 2, sofa[0], sofa[2]
        ahead = (tx - sx) * (1 if back in (0, 2) else -1)
        return lo <= mid <= hi and 1.5 <= ahead <= 4.0


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def seed_of(f):
    """The flat's own seed: from its outline and walls, so moving its file keeps its furniture."""
    return int(hashlib.sha256(json.dumps([f["outline"], f["walls"]]).encode()).hexdigest()[:8], 16)


ABOUT = ("Furniture by spider.furnish (its SIZES: catalogue sizes, as IKEA's PAX wardrobe 100 x 58 cm, beds for 160 x "
         "200 and 90 x 200 cm mattresses, KIVIK sofa 228 x 95 cm, BILLY bookcase 80 x 28 cm, a 140 x 80 cm dining "
         "table, a 120 x 60 cm desk, a 90 x 55 cm coffee table); tables and desks are their four legs, the robot fits "
         "under them (flat.TABLE_RULE), the rest boxes; chairs are drawn anew each arena (SPIDER_CHAIRS).")


def furnish(f):
    """f with its furniture placed anew (PLAN), and what did not fit: [(room, piece)]."""
    bare = dict(f, fixtures=[x for x in f["fixtures"] if not x.get("furniture")])
    work = Furnisher(bare, np.random.default_rng(seed_of(bare)))
    for k, (r, pieces) in enumerate(plan(bare)):
        work.room(k, pieces)
    # The grid here only nears flat's (which fills boxes with posts): while the robot can no longer get into a room
    # there, the last piece goes.
    names = [r["name"] for r in bare["rooms"]]
    while True:
        out = dict(bare, fixtures=bare["fixtures"] + work.pieces)
        reach = flat.rooms_reached(out)
        cut = [names.index(n) for n, c in reach.items() if c["bare reach"] > 0 and c["furnished reach"] == 0]
        if not cut:
            break
        # A room the way to which is through another (a bathroom through a bedroom): the pieces of the rooms that
        # lost floor.
        last = [n for n, k in enumerate(work.where) if k in cut] or [
            n for n, k in enumerate(work.where) if reach[names[k]]["furnished reach"] < reach[names[k]]["bare reach"]]
        n = last[-1]
        work.skipped.append((names[work.where[n]], work.pieces[n]["name"]))
        del work.pieces[n], work.where[n]
    about = bare["about"]
    for old in (" Furniture by spider.furnish", ):
        if old in about:
            about = about[:about.index(old)]
    about = about.replace("; furniture that moves is left out", "").replace(
        "; furniture that moves is not here yet", "")
    return dict(bare, about=about.rstrip() + " " + ABOUT, fixtures=out["fixtures"]), work.skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flats", nargs="+")
    parser.add_argument("--dry", action="store_true", help="print what would be placed, write nothing")
    args = parser.parse_args()
    for path in args.flats:
        f, skipped = furnish(flat.load(path))
        pieces = [x["name"] for x in f["fixtures"] if x.get("furniture")]
        print(f"{path}: {len(pieces)} pieces: {', '.join(pieces)}" +
              (f"; no place for {', '.join(f'{p} in the {r}' for r, p in skipped)}" if skipped else ""))
        if not args.dry:
            Path(path).write_text(json.dumps(f, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
