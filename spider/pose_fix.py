"""The heading fixed by the walls (experiment 217): every flat's walls run along two axes at a right angle, so the
walls the camera's rays meet tell the heading to a quarter turn. PoseFix takes the dead-reckoned pose a brain is told
(forage2d's SPIDER_ODOMETRY) and gives it back mended. It keeps the ends of its rays over the last WINDOW decisions in
its mended frame (a cloud); every EVERY decisions it finds the turn (within a quarter turn) at which the cloud's
projections on two axes at a right angle are sharpest, and takes that as how far its heading is off the walls' axes.
Unless that is more than GATE off (it has lost the axes, or the walls seen are a slant), the correction turns a share
GAIN of the way, and a bias estimate (the gyro's) a share BIAS_GAIN, taken off each decision it moved. The position is
summed from the odometry's steps turned by the correction. The axes are the map's (the start's frame is the flat's
here; the real robot would take them from its first walls). With SHIFT (SPIDER_POSE_FIX=2) the position is mended too:
the rays' ends that leave the cloud are counted in a map of the fix's own (MAP_CELL cells), and every EVERY decisions
the cloud is shifted, up to SHIFT m each way, to where most of its ends fall on that map's ends; the position (and the
cloud) moves a share SHIFT_GAIN of that way. With ANCHOR (SPIDER_POSE_FIX=3) the plates are the marks: as it starts to
charge, it is on a plate, so on the one its memory (the brain's food, known) holds nearest, if within ANCHOR_REACH,
and its position (and the cloud) moves ANCHOR_GAIN of the way to that plate's mark. With KALMAN (SPIDER_POSE_FIX=4) the shares are a Kalman
filter's over the heading's error and the bias (both in degrees): the error grows by the bias and Q_HEADING each
decision it moved, a cloud's turn reads the error with R_OFF; so with no bias the shares shrink as the readings pile
up, instead of turning the heading by each cloud's error. With STILL (SPIDER_POSE_FIX=5, a control) it reads the
walls as 1 does but mends nothing. SPIDER_POSE_FIX=6 is KALMAN with ANCHOR, 7 KALMAN with SHIFT. With KINDS
(SPIDER_POSE_FIX=8) the KALMAN filter keeps a bias for each kind of walking (forage2d.gait_kind of the brain's last
command: turning left, right, walking, standing; experiment 224), as the gyro drifts by what the legs do (the Gyro
session); each moved decision adds its kind's bias. With SCALE (SPIDER_POSE_FIX=9, KALMAN with it) the filter keeps the
gyro's turn scale too (a fraction): each decision's told turn adds that fraction of itself to the error (experiment 227:
the gyro reads turns about 0.8 % short, the Overhead session, and f4 dies 160 times against 37 for it)."""

import math
import os

import numba
import numpy as np

# The measured camera's errors (forage2d.MEASURED_PLACE, 17 % by place) bend the walls it sees: a 20 s cloud's axes are
# off by 8.5° (median; 30° in one of ten) in flat 5, by 2° with the error field off. Replayed against a drift of
# 0.08°/s while awake (flat 5, 64 robots, 1200 s), these held the heading best: within 5° half the time, 22° nine in ten,
# lost (more than 45° off) 3 % of the time; with no fix 25°, 68° and 25 %. Single pieces of wall (three rays in a line)
# did worse (6°, 20°, 3 % with no bias estimate; with it no better).
WINDOW = 20
EVERY = 5
GAIN = 0.1
BIAS_GAIN = 0.0005
GATE = math.radians(20.0)
BIN = 0.05
LEAST = 15
TURNS = np.radians(np.arange(-45.0, 45.0, 0.5))
SHIFT = 0.3
SHIFT_GAIN = 0.5
MAP_CELL = 0.05
# The map's ends that a shift must find (its score less the unshifted one's) before the position follows, and the score
# a metre of shift costs (along a corridor every shift scores alike: then none).
SHIFT_LEAST = 5.0
SHIFT_COST = 2.0
PIECE = 0.4
ANCHOR_REACH = 1.5
ANCHOR_GAIN = 1.0
PIECE_OFF = math.radians(15.0)
# A cloud's turn is off by 8.3° (sd; mean -0.5°) in flat 5 with the true heading, correlated with the next one's (0.5)
# but not beyond: R_OFF counts it as 12°. Q_HEADING (a moved decision) lets the error wander 1° in 400 s moving;
# BIAS_PRIOR is the gyro's bias (sd) before any reading (0.08°/s measured), Q_BIAS lets it wander.
R_OFF = math.radians(12.0)
Q_HEADING = math.radians(0.05)
BIAS_PRIOR = math.radians(0.1)
Q_BIAS = math.radians(0.0005)
# SCALE_PRIOR is the gyro's turn scale (sd, a fraction) before any reading: 0.8 % measured, its spread a guess.
SCALE_PRIOR = 0.01
# SPIDER_POSE_GATE=K: a Kalman filter's gate widens to K times the spread it expects of a reading (its heading's
# variance and R_OFF), up to the quarter turn's half the search spans, so a heading the filter knows it may have lost is
# still read (exp224). Unset or 0: GATE.
GATE_SIGMAS = float(os.environ.get("SPIDER_POSE_GATE") or 0)
# SPIDER_POSE_SHIFT="REACH,GAIN[,LEAST[,COST]]" sets SHIFT, SHIFT_GAIN, SHIFT_LEAST and SHIFT_COST (exp225).
if os.environ.get("SPIDER_POSE_SHIFT"):
    _s = [float(v) for v in os.environ["SPIDER_POSE_SHIFT"].split(",")]
    SHIFT, SHIFT_GAIN = _s[:2]
    if len(_s) > 2:
        SHIFT_LEAST = _s[2]
    if len(_s) > 3:
        SHIFT_COST = _s[3]
# SPIDER_POSE_ANCHOR="REACH,GAIN" sets ANCHOR_REACH and ANCHOR_GAIN (exp226).
if os.environ.get("SPIDER_POSE_ANCHOR"):
    ANCHOR_REACH, ANCHOR_GAIN = [float(v) for v in os.environ["SPIDER_POSE_ANCHOR"].split(",")]
# SPIDER_POSE_Q="HEADING,BIAS[,PRIOR]" (degrees) sets Q_HEADING, Q_BIAS (exp219: a steadier heading) and BIAS_PRIOR
# (exp220: the bias left by a gyro calibrated while lying).
if os.environ.get("SPIDER_POSE_Q"):
    _q = [math.radians(float(v)) for v in os.environ["SPIDER_POSE_Q"].split(",")]
    Q_HEADING, Q_BIAS = _q[:2]
    if len(_q) > 2:
        BIAS_PRIOR = _q[2]


@numba.njit(cache=True)
def sharpest(points, count, turns, bin):
    """The turn of the turns at which count points' projections on two axes at a right angle fill the fewest BIN-wide
    bins most (the sum of the bins' counts squared, both axes; the mean of the turns that tie, as a wall seen nearly
    square fills one bin over a few turns), and that sum against the turns' median."""
    best, k_best = -1.0, 0
    scores = np.zeros(len(turns))
    lo = np.empty(2)
    for k in range(len(turns)):
        c, s = math.cos(turns[k]), math.sin(turns[k])
        score = 0.0
        for axis in range(2):
            lo[axis] = 1e18
            for i in range(count):
                w = points[i, 0] * c + points[i, 1] * s if axis == 0 else -points[i, 0] * s + points[i, 1] * c
                lo[axis] = min(lo[axis], w)
            bins = np.zeros(1024)
            for i in range(count):
                w = points[i, 0] * c + points[i, 1] * s if axis == 0 else -points[i, 0] * s + points[i, 1] * c
                bins[min(int((w - lo[axis]) / bin), 1023)] += 1
            score += (bins * bins).sum()
        scores[k] = score
        if score > best:
            best, k_best = score, k
    tied, total = 0, 0.0
    for k in range(len(turns)):
        if scores[k] >= best:
            tied += 1
            total += turns[k]
    return total / tied, best / max(np.median(scores), 1e-9)


@numba.njit(cache=True, inline="always")
def on_map(counts, side, extent, cell, x, y):
    u, v = (x + extent) / cell - 0.5, (y + extent) / cell - 0.5
    i, j = int(math.floor(u)), int(math.floor(v))
    if i < 0 or j < 0 or i + 1 >= side or j + 1 >= side:
        return 0.0
    a, b = u - i, v - j
    return ((1 - a) * (1 - b) * min(counts[i * side + j], 3.0) + a * (1 - b) * min(counts[(i + 1) * side + j], 3.0)
            + (1 - a) * b * min(counts[i * side + j + 1], 3.0) + a * b * min(counts[(i + 1) * side + j + 1], 3.0))


@numba.njit(cache=True)
def best_shift(counts, side, extent, cell, points, count, reach, cost):
    """The shift (dx, dy) within reach each way that puts count points on the map's counts most (bilinear, each cell
    counting at most 3), less cost a metre of shift; and how much more that scores than no shift."""
    def score(dx, dy):
        total = 0.0
        for i in range(count):
            total += on_map(counts, side, extent, cell, points[i, 0] + dx, points[i, 1] + dy)
        return total
    still = score(0.0, 0.0)
    best, bx, by = still, 0.0, 0.0
    step = 0.04
    k = int(round(reach / step))
    for a in range(-k, k + 1):
        for b in range(-k, k + 1):
            dx, dy = a * step, b * step
            s = score(dx, dy) - cost * math.sqrt(dx * dx + dy * dy)
            if s > best:
                best, bx, by = s, dx, dy
    cx, cy = bx, by
    for a in range(-4, 5):
        for b in range(-4, 5):
            dx, dy = cx + a * 0.01, cy + b * 0.01
            s = score(dx, dy) - cost * math.sqrt(dx * dx + dy * dy)
            if s > best:
                best, bx, by = s, dx, dy
    return bx, by, best - still


@numba.njit(cache=True, inline="always")
def count(counts, side, extent, cell, px, py, weight):
    u, v = (px + extent) / cell - 0.5, (py + extent) / cell - 0.5
    a, b = int(math.floor(u)), int(math.floor(v))
    if 0 <= a and 0 <= b and a + 1 < side and b + 1 < side:
        x, y = u - a, v - b
        counts[a * side + b] += weight * (1 - x) * (1 - y)
        counts[(a + 1) * side + b] += weight * x * (1 - y)
        counts[a * side + b + 1] += weight * (1 - x) * y
        counts[(a + 1) * side + b + 1] += weight * x * y


@numba.njit(cache=True)
def count_ends(counts, side, extent, cell, points):
    """A frame's rays' ends (left first) counted in the map as walls: each end, bilinearly over the four cells around
    it (as on_map reads them), and the line to the next ray's end when that is a piece of wall along an axis (shorter
    than PIECE, within PIECE_OFF of an axis), every half a cell along it; so that sliding along a wall seen gains
    nothing."""
    for i in range(len(points)):
        if points[i, 0] != points[i, 0]:
            continue
        count(counts, side, extent, cell, points[i, 0], points[i, 1], 1.0)
        if i + 1 < len(points) and points[i + 1, 0] == points[i + 1, 0]:
            dx, dy = points[i + 1, 0] - points[i, 0], points[i + 1, 1] - points[i, 1]
            length = math.sqrt(dx * dx + dy * dy)
            if 0 < length < PIECE and min(abs(dx), abs(dy)) < length * math.sin(PIECE_OFF):
                steps = int(length / (cell / 2))
                for k in range(1, steps + 1):
                    f = k / (steps + 1)
                    count(counts, side, extent, cell, points[i, 0] + f * dx, points[i, 1] + f * dy, 1.0)


class PoseFix:
    def __init__(self, n, shift=False, anchor=False, kalman=False, still=False, kinds=False, scale=False):
        self.shift, self.anchor, self.kalman, self.still, self.kinds = shift, anchor, kalman, still, kinds
        self.scale = scale
        self.p = np.zeros((n, 2, 2))
        self.p[:, 1, 1] = BIAS_PRIOR ** 2
        if scale:
            # The heading's error, the bias, the turn scale.
            self.p = np.zeros((n, 3, 3))
            self.p[:, 1, 1], self.p[:, 2, 2] = BIAS_PRIOR ** 2, SCALE_PRIOR ** 2
        self.turn_scale = np.zeros(n)
        if kinds:
            # The heading's error, then the bias of each kind (left, right, walking, standing).
            self.p = np.zeros((n, 5, 5))
            self.p[:, 1:, 1:] = np.eye(4) * BIAS_PRIOR ** 2
            self.biases = np.zeros((n, 4))
        self.charging = np.zeros(n, bool)
        self.anchors = np.zeros(n, np.int64)
        self.counts = None
        self.shifts = np.zeros(n, np.int64)
        self.correction = np.zeros(n)
        self.bias = np.zeros(n)
        self.pos = None
        self.last = None
        self.heading = None
        self.cloud = None
        self.decisions = 0
        self.fixes = np.zeros(n, np.int64)

    def __call__(self, o, brain=None):
        from spider import forage2d
        pos, heading = np.asarray(o["pos"], float), np.asarray(o["heading"], float)
        if self.pos is None:
            self.pos, self.last, self.heading = pos.copy(), pos.copy(), heading.copy()
        moved = (np.abs(heading - self.heading) > 1e-12) | (np.abs(pos - self.last).max(axis=1) > 1e-12)
        if self.kinds:
            command = getattr(brain, "command", None)
            kind = forage2d.gait_kind(np.asarray(command, float)[:, :3]) if command is not None else \
                np.full(len(pos), -1)
            self.kind = np.where(kind < 0, 3, kind)
            self.bias = self.biases[np.arange(len(pos)), self.kind]
        turn = (heading - self.heading + math.pi) % (2 * math.pi) - math.pi
        self.correction = self.correction - np.where(moved, self.bias + self.turn_scale * turn, 0.0)
        if self.kinds and moved.any():
            r = np.flatnonzero(moved)
            f = np.tile(np.eye(5), (len(r), 1, 1))
            f[np.arange(len(r)), 0, 1 + self.kind[r]] = 1.0
            p = f @ self.p[r] @ f.transpose(0, 2, 1)
            p[:, 0, 0] += Q_HEADING ** 2
            p[np.arange(len(r)), 1 + self.kind[r], 1 + self.kind[r]] += Q_BIAS ** 2
            self.p[r] = p
        elif self.scale and moved.any():
            r = np.flatnonzero(moved)
            f = np.tile(np.eye(3), (len(r), 1, 1))
            f[:, 0, 1], f[:, 0, 2] = 1.0, turn[r]
            p = f @ self.p[r] @ f.transpose(0, 2, 1)
            p[:, 0, 0] += Q_HEADING ** 2
            p[:, 1, 1] += Q_BIAS ** 2
            self.p[r] = p
        elif self.kalman and moved.any():
            p = self.p[moved]
            h, c, b = p[:, 0, 0], p[:, 0, 1], p[:, 1, 1]
            self.p[moved] = np.stack([np.stack([h + 2 * c + b + Q_HEADING ** 2, c + b], -1),
                                      np.stack([c + b, b + Q_BIAS ** 2], -1)], -2)
        c, s = np.cos(self.correction), np.sin(self.correction)
        d = pos - self.last
        self.pos = self.pos + np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)
        self.last, self.heading = pos.copy(), heading.copy()
        if self.anchor and "charging" in o and brain is not None:
            charging = np.asarray(o["charging"]) > 0
            for r in np.flatnonzero(charging & ~self.charging & brain.known.any(axis=1)):
                marks = brain.food[r, brain.known[r], :2]
                d = np.linalg.norm(marks - self.pos[r], axis=1)
                if d.min() < ANCHOR_REACH:
                    move = ANCHOR_GAIN * (marks[d.argmin()] - self.pos[r])
                    self.pos[r] += move
                    if self.cloud is not None:
                        self.cloud[:, r] += move
                    self.anchors[r] += 1
            self.charging = charging
        if "walls" in o and np.shape(o["walls"])[1] == forage2d.WALL_RAYS:
            self.keep(np.asarray(o["walls"], float), heading + self.correction + np.asarray(o.get("pan", 0.0)),
                      forage2d, moved)
        out = dict(o)
        out["pos"], out["heading"] = self.pos.copy(), heading + self.correction
        if "normal" in o:
            out["normal"] = forage2d.turned(np.asarray(o["normal"], float), self.correction)
        return out

    def keep(self, walls, look, forage2d, moved):
        n, rays = walls.shape
        if self.cloud is None:
            self.cloud = np.full((WINDOW, n, rays, 2), np.nan)
        angles = look[:, None] + forage2d.WALL_ANGLES[None]
        ends = self.pos[:, None] + walls[..., None] * np.stack([np.cos(angles), np.sin(angles)], -1)
        # Standing (lying, asleep) it sees the same walls with the same error over and over: only what it saw as it
        # moved counts, or the fix turns it round that one view's error and learns a bias from it (exp217).
        good = (walls > forage2d.WALL_NEAR[None] + 0.02) & (walls < forage2d.WALL_REACH - 0.05) & moved[:, None]
        slot = self.decisions % WINDOW
        if self.shift:
            from spider.planner2d import EXTENT
            side = int(round(2 * EXTENT / MAP_CELL))
            if self.counts is None:
                self.counts = np.zeros((n, side * side), np.float32)
            if self.decisions >= WINDOW:
                for r in range(n):
                    count_ends(self.counts[r], side, EXTENT, MAP_CELL, np.ascontiguousarray(self.cloud[slot, r]))
        self.cloud[slot] = np.where(good[..., None], ends, np.nan)
        self.decisions += 1
        if self.decisions < WINDOW or self.decisions % EVERY:
            return
        for r in range(n):
            points = self.cloud[:, r].reshape(-1, 2)
            points = points[~np.isnan(points[:, 0])]
            if len(points) < LEAST:
                continue
            off, _ = sharpest(np.ascontiguousarray(points), len(points), TURNS, BIN)
            gate = GATE
            if GATE_SIGMAS and (self.kalman or self.kinds or self.scale):
                gate = min(max(GATE, GATE_SIGMAS * math.sqrt(self.p[r, 0, 0] + R_OFF ** 2)), math.radians(44.0))
            if abs(off) < gate and not self.still:
                if self.kinds:
                    p = self.p[r]
                    k = p[:, 0] / (p[0, 0] + R_OFF ** 2)
                    self.p[r] = p - np.outer(k, p[0])
                    self.correction[r] -= k[0] * off
                    self.biases[r] += k[1:] * off
                elif self.scale:
                    p = self.p[r]
                    k = p[:, 0] / (p[0, 0] + R_OFF ** 2)
                    self.p[r] = p - np.outer(k, p[0])
                    self.correction[r] -= k[0] * off
                    self.bias[r] += k[1] * off
                    self.turn_scale[r] += k[2] * off
                elif self.kalman:
                    p = self.p[r]
                    k = p[:, 0] / (p[0, 0] + R_OFF ** 2)
                    self.p[r] = p - np.outer(k, p[0])
                    self.correction[r] -= k[0] * off
                    self.bias[r] += k[1] * off
                else:
                    self.correction[r] -= GAIN * off
                    self.bias[r] += BIAS_GAIN * off
                self.fixes[r] += 1
            if self.shift:
                from spider.planner2d import EXTENT
                side = int(round(2 * EXTENT / MAP_CELL))
                dx, dy, gain = best_shift(self.counts[r], side, EXTENT, MAP_CELL, np.ascontiguousarray(points),
                                          len(points), SHIFT, SHIFT_COST)
                if gain > SHIFT_LEAST and (dx or dy):
                    move = SHIFT_GAIN * np.array([dx, dy])
                    self.pos[r] += move
                    self.cloud[:, r] += move
                    self.shifts[r] += 1
