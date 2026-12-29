"""The position and the mats estimated together (Plan item 30, experiment 260): a Kalman filter over the robot's
position and every mat's (or tag plate's) place, the textbook landmark SLAM (Smith, Self and Cheeseman 1990; Thrun,
Burgard and Fox, Probabilistic Robotics, ch. 10). Without it the brain's position is dead-reckoned (mended in heading
only, by spider/pose_fix.py's f4) and each plate's mark is overwritten from that drifting position at every sighting,
so a slid position leaves marks where the plates are not (exp254: 0.41 m off at 2 h). Mending the position alone moves
it away from the marks taken with it (exp225 killed so); here a sighting of a plate seen before mends the position and
every mark at once, through their covariances, so the marks move with the position they were taken from.

The heading is the brain's (f4's) plus an error the filter keeps in its state (started at f4's spread, wandering
Q_TURN rad² a metre walked): a heading a few degrees off moves the position more with every metre, an error that white
noise a step would understate (a first version so was sure of positions it had lost: a quarter of them outside its 95 %
ellipse after 15 min). The step's scale error is in the state too (SCALE_SD, wandering Q_SCALE a metre): taken for
white noise, the real robot's 5 % (exp216) left 27 % of the positions outside the ellipse; a plate seen near and far
tells it, as the camera reads true distances (exp261). A step walked adds Q_WALK m² a metre to the position's
variance; a plate seen is a vector from the position to the mark (the camera's eye ahead of the body, its bearing and
distance, off by BEARING and DISTANCE as the real detector reads the green disc), turned by the heading's error.
Lying down on a plate and starting to charge says the mark is under the body (within LIE m); where the charge is
counted from the believed place (the real robot without a contact), only docked, the body's sense of the contact, does.
A sighting farther than GATE (the chi-square of two degrees of freedom: the share 0.999) from what the filter expects is
not used, and the brain is not told it (which -1): a mark the filter holds sure can no longer be dragged by one bad
sighting. After REJECTS such in a row of one plate the filter first takes itself for lost (a slide or a stall the
odometry missed): its position's spread grows by LOST m and its heading's by LOST_TURN, and the sighting is tried again.
Only if it still does not fit is the mark taken for moved (an owner moved the mat) and started again from the sighting.

Which mat a sighting is, the filter finds itself, the same in the model and on the robot (exp264): the camera sees a
green disc, not its name, so the world's which (and mat_which) says only that a mat is seen. A sighting is the mark
nearest where it puts the mat (from the filter's pose) within MERGE m; else it is a mat not mapped yet (tentative): one
mapped (the next free mark) only once seen in CONFIRM decisions, each within MERGE of the tentative's first sighting and
no more than EXPIRE s after the one before; a single false sighting (one on the bare parquet mapped a mat the robot lay
on: robot/captures/land-20261227) maps nothing. The brain is told the mark's index (which), -1 while tentative.
SPIDER_MAT_CONFIRM="CONFIRM,EXPIRE[,MERGE]" sets them.

SPIDER_MAT_REVISIT=1 (exp270) asks whether a distant sighting could be a known mark after a poor walk. A tentative
keeps the marks passing the joint gate on every look. Use a unique survivor after at least two decisions, wait if
several remain, or apply the usual birth rule if none remain. Only the deciding look enters the filter.

SPIDER_MAT_BELIEF=1 (exp271, requirements-slam.txt) instead keeps the alternatives for doubtful readings,
using a separate sonar history to check a return before it moves the map (spider/mat_belief.py).

SPIDER_MAT_SLAM="BEARING,DISTANCE,Q_WALK,Q_TURN,SCALE_SD" (degrees, a fraction, m² a metre, degrees² a metre, a
fraction, 0 leaving the scale out; any may go, "1" alone the defaults) turns it on in spider/memory_map.py
(MemoryMap.prepare, after the heading's fix). Q_WALK and Q_TURN were tuned on exp254's world (f4, the gyro's bias
0.02°/s, sightings off by 4° and 8 %): 99 % of the true positions inside the filter's 95 % ellipse after 15 min, the
error 0.10 m against a claimed 0.13 m (exp260)."""

import math
import os

import numpy as np
from numba import njit

BEARING = math.radians(4.0)
DISTANCE = 0.08
Q_WALK = 0.001
# The heading's error (left by the heading's fix) wanders this much (rad²) a metre walked.
Q_TURN = math.radians(0.5) ** 2
# The step's scale error (a fraction: the told step is 1 + s times too long): its prior spread and how much (squared)
# it wanders a metre walked. The real robot's step was measured 5 % off (exp216); 0 leaves it out.
SCALE_SD = 0.05
Q_SCALE = 1e-6
# A heading's spread when the brain keeps none (no Kalman heading fix): about f4's median error (exp254).
HEADING_SD = math.radians(3.5)
NEAREST = 0.05
LIE = 0.05
LIE_REACH = 0.4
GATE = 13.8
REJECTS = 3
LOST = 0.3
LOST_TURN = math.radians(10.0)
UNKNOWN = 1e6
# Which mat a sighting is (see above): MERGE half the 1.5 m the flats keep their mats apart (spider/flat.py), well
# beyond the detector's error (5-18 % long at 1-2 m, wiki experiment 245); TENTATIVE mats not mapped yet held at once.
MERGE = 0.75
CONFIRM = 2
EXPIRE = 10.0
TENTATIVE = 4
_c = os.environ.get("SPIDER_MAT_CONFIRM")
if _c:
    _v = [float(v) for v in _c.split(",")]
    CONFIRM = int(_v[0])
    EXPIRE = _v[1] if len(_v) > 1 else EXPIRE
    MERGE = _v[2] if len(_v) > 2 else MERGE

SLAM = os.environ.get("SPIDER_MAT_SLAM")
if SLAM:
    _v = [float(v) for v in SLAM.split(",")] if SLAM != "1" else []
    BEARING = math.radians(_v[0]) if len(_v) > 0 else BEARING
    DISTANCE = _v[1] if len(_v) > 1 else DISTANCE
    Q_WALK = _v[2] if len(_v) > 2 else Q_WALK
    Q_TURN = math.radians(_v[3]) ** 2 if len(_v) > 3 else Q_TURN
    SCALE_SD = _v[4] if len(_v) > 4 else SCALE_SD
# The state: the position (x, y), the heading's error, the step's scale error, then each plate's mark (x, y).
BASE = 4


@njit(cache=True)
def _update(mean, p, k, w, perp, r, apply=True):
    """One plate's reading into one robot's mean and p: w (2) the vector from the position to mark k as read (turned
    by the heading's error the filter holds), perp (2) its derivative by that error, r (2 x 2) its covariance. Returns
    the reading's squared Mahalanobis distance before the update (not updated if over GATE or just testing a match)."""
    m = BASE + 2 * k
    # ph = p @ H.T with H = [-I, -perp, I] on (position, heading's error, mark).
    ph = p[:, m:m + 2] - p[:, :2]
    ph[:, 0] -= perp[0] * p[:, 2]
    ph[:, 1] -= perp[1] * p[:, 2]
    s = ph[m:m + 2, :] - ph[:2, :] + r
    s[0, :] -= perp[0] * ph[2, :]
    s[1, :] -= perp[1] * ph[2, :]
    det = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
    if det <= 0.0:
        return np.inf
    inv = np.empty((2, 2))
    inv[0, 0], inv[0, 1], inv[1, 0], inv[1, 1] = s[1, 1] / det, -s[0, 1] / det, -s[1, 0] / det, s[0, 0] / det
    v = w - (mean[m:m + 2] - mean[:2])
    d2 = v[0] * (inv[0, 0] * v[0] + inv[0, 1] * v[1]) + v[1] * (inv[1, 0] * v[0] + inv[1, 1] * v[1])
    if not apply or d2 > GATE:
        return d2
    gain = ph @ inv
    mean += gain @ v
    p -= gain @ ph.T
    # Kept symmetric against rounding.
    p[:] = (p + p.T) / 2
    return d2


@njit(cache=True)
def _start(mean, p, k, w, perp, r):
    """Mark k started from a reading (w, perp, r as _update's): as sure as the position, the heading and the
    reading."""
    m = BASE + 2 * k
    p[m:m + 2, :] = 0.0
    p[:, m:m + 2] = 0.0
    mean[m:m + 2] = mean[:2] + w
    rows = p[:2, :].copy()
    rows[0, :] += perp[0] * p[2, :]
    rows[1, :] += perp[1] * p[2, :]
    p[m:m + 2, :] = rows
    p[:, m:m + 2] = rows.T
    corner = rows[:, :2].copy()
    corner[:, 0] += perp[0] * rows[:, 2]
    corner[:, 1] += perp[1] * rows[:, 2]
    p[m:m + 2, m:m + 2] = corner + r


@njit(cache=True)
def _candidate(first, count, last, call, q, x, y, now, merge, expire):
    """The nearest live tentative mark or a fresh slot, evicting the oldest only when full."""
    j, best, free = -1, merge, -1
    for t in range(first.shape[1]):
        if count[q, t] > 0 and now - last[q, t] > expire:
            count[q, t] = 0
        if count[q, t] == 0:
            if free < 0 or last[q, t] < last[q, free]:
                free = t
            continue
        d = math.sqrt((first[q, t, 0] - x) ** 2 + (first[q, t, 1] - y) ** 2)
        if d <= best:
            j, best = t, d
    if j < 0:
        j = free if free >= 0 else np.argmin(last[q])
        first[q, j, 0], first[q, j, 1], count[q, j], call[q, j] = x, y, 0, -1
    return j


@njit(cache=True)
def _associate(mean, known, first, count, last, call, rows, ws, now, decision, ks, merge, confirm, expire,
               p, perps, rs, possible):
    """Which mark each robot rows[i]'s sighting (ws[i]: the vector from the filter's position to the mat) is: ks[i]
    the nearest known within merge, else the next free one once its tentative (first, count, last, call: robot x
    TENTATIVE) has been seen in confirm decisions, none more than expire s after the one before, else -1."""
    limit = known.shape[1]
    for i in range(len(rows)):
        q = rows[i]
        x, y = mean[q, 0] + ws[i, 0], mean[q, 1] + ws[i, 1]
        ks[i], best = -1, merge
        for k in range(limit):
            if known[q, k]:
                d = math.sqrt((mean[q, BASE + 2 * k] - x) ** 2 + (mean[q, BASE + 1 + 2 * k] - y) ** 2)
                if d <= best:
                    ks[i], best = k, d
        if ks[i] >= 0:
            continue
        j = _candidate(first, count, last, call, q, x, y, now, merge, expire)
        if call[q, j] != decision:
            # Test only the old marks that also fitted all earlier looks at this tentative.
            for k in range(possible.shape[2]):
                if count[q, j] == 0 or possible[q, j, k]:
                    possible[q, j, k] = known[q, k] and _update(
                        mean[q], p[q], k, ws[i], perps[i], rs[i], False) <= GATE
            count[q, j] += 1
            call[q, j] = decision
        last[q, j] = now
        matches, old = 0, -1
        for k in range(possible.shape[2]):
            if possible[q, j, k]:
                matches += 1
                old = k
        if matches:
            if matches == 1 and count[q, j] >= 2:
                ks[i] = old
                count[q, j] = 0
            continue
        if count[q, j] >= confirm:
            for k in range(limit):
                if not known[q, k]:
                    ks[i] = k
                    count[q, j] = 0
                    break


@njit(cache=True)
def _sightings(mean, p, known, rejects, rows, ks, ws, perps, rs, used, moved):
    """Each robot rows[i]'s sighting of mark ks[i] (-1: none; ws[i], perps[i], rs[i] as _update's) into the filter:
    used[i] whether it was used (started a mark, mended, or, after REJECTS refused, mended as lost or started again:
    moved[q] counts those)."""
    for i in range(len(rows)):
        q, k = rows[i], ks[i]
        if k < 0:
            continue
        if not known[q, k]:
            _start(mean[q], p[q], k, ws[i], perps[i], rs[i])
            known[q, k] = True
            rejects[q, k] = 0
            used[i] = True
            continue
        d2 = _update(mean[q], p[q], k, ws[i], perps[i], rs[i])
        if d2 <= GATE:
            rejects[q, k] = 0
            used[i] = True
        else:
            rejects[q, k] += 1
            if rejects[q, k] >= REJECTS:
                # Lost or moved: first the filter takes itself for lost (a slide or a stall the odometry missed) and
                # tries the reading again; only if it still does not fit is the plate taken for moved.
                p[q, 0, 0] += LOST ** 2
                p[q, 1, 1] += LOST ** 2
                p[q, 2, 2] += LOST_TURN ** 2
                if _update(mean[q], p[q], k, ws[i], perps[i], rs[i]) > GATE:
                    _start(mean[q], p[q], k, ws[i], perps[i], rs[i])
                    moved[q] += 1
                rejects[q, k] = 0
                used[i] = True


def reading(eye_x, heading, cam, bearing, distance):
    """A plate seen at bearing (off the body's heading, radians) and distance (m) from a camera eye_x m ahead of the
    body along cam (the camera's heading, the body's and its pan): the vector from the body to the plate (n x 2) and its
    covariance (n x 2 x 2); as memory_map.remember marks it. The heading's own error is the filter's state."""
    a = heading + bearing
    u = np.stack([np.cos(a), np.sin(a)], -1)
    v = np.stack([-u[:, 1], u[:, 0]], -1)
    y = eye_x * np.stack([np.cos(cam), np.sin(cam)], -1) + distance[:, None] * u
    along = np.maximum(DISTANCE * distance, NEAREST) ** 2
    across = np.maximum(distance, NEAREST) ** 2 * BEARING ** 2
    r = along[:, None, None] * u[:, :, None] * u[:, None, :] + across[:, None, None] * v[:, :, None] * v[:, None, :]
    return y, r


def turned(y, delta):
    """Vectors y (n x 2) turned by delta (n) and their derivatives by it."""
    c, s = np.cos(delta), np.sin(delta)
    w = np.stack([c * y[:, 0] - s * y[:, 1], s * y[:, 0] + c * y[:, 1]], -1)
    return w, np.stack([-w[:, 1], w[:, 0]], -1)


class MatSlam:
    """The filter for n robots and up to limit plates each (memory_map's TAG_LIMIT). The state: the position (x, y),
    the heading's error left by the heading's fix (rad, added to it) and each plate's mark (x, y)."""

    def __init__(self, n, limit, *, revisit=None, merge=None, confirm=None, belief=None):
        self.n, self.limit = n, limit
        self.merge = MERGE if merge is None else merge
        self.confirm = CONFIRM if confirm is None else confirm
        if revisit is None:
            revisit = os.environ.get("SPIDER_MAT_REVISIT") == "1"
        if belief is None:
            belief = os.environ.get("SPIDER_MAT_BELIEF") == "1"
        self.belief = None
        if belief:
            if revisit:
                raise ValueError("select either SPIDER_MAT_REVISIT or SPIDER_MAT_BELIEF")
            from spider.mat_belief import MatBelief
            self.belief = MatBelief(n, limit)
        self.possible = np.zeros((n, TENTATIVE, limit if revisit else 0), bool)
        self.mean = np.zeros((n, BASE + 2 * limit))
        self.p = np.zeros((n, BASE + 2 * limit, BASE + 2 * limit))
        self.known = np.zeros((n, limit), bool)
        self.rejects = np.zeros((n, limit), np.int64)
        self.last = None
        self.charging = np.zeros(n, bool)
        self.refused = np.zeros(n, np.int64)
        self.mended = np.zeros(n, np.int64)
        self.moved = np.zeros(n, np.int64)
        self.jump = np.zeros((n, 2))
        self.turn = np.zeros(n)
        # Mats seen not yet mapped (_associate), and the decisions made.
        self.first = np.zeros((n, TENTATIVE, 2))
        self.count = np.zeros((n, TENTATIVE), np.int64)
        self.seen_last = np.full((n, TENTATIVE), -np.inf)
        self.call = np.full((n, TENTATIVE), -1, np.int64)
        self.decision = 0
        self.now = -np.inf
        # Sightings held as a mat not mapped yet, so far.
        self.tentative = np.zeros(n, np.int64)
        # The mark each of this decision's sightings was taken for (o's which, mat_which; -1 none or not mapped).
        self.which = {}

    def pending(self, r):
        """Robot r's mats seen not yet mapped (and not forgotten): (sightings, position) each."""
        return [(int(self.count[r, t]), self.first[r, t].copy()) for t in range(self.first.shape[1])
                if self.count[r, t] > 0 and self.now - self.seen_last[r, t] <= EXPIRE]

    def hypotheses(self, r):
        """Unresolved associations at their last sighting, as (time, modes) for each live tentative."""
        if self.belief is None:
            return []
        return [(self.seen_last[r, t], modes) for t, modes in enumerate(self.belief.pending[r])
                if modes and self.count[r, t] > 0 and self.now - self.seen_last[r, t] <= EXPIRE]

    def mark(self, r, k):
        """Robot r's mark of plate k (x, y), a copy."""
        return self.mean[r, BASE + 2 * k:BASE + 2 + 2 * k].copy()

    def spread(self):
        """The position's spread (m, the root of its covariance's larger eigenvalue), one a robot."""
        a, b, c = self.p[:, 0, 0], self.p[:, 0, 1], self.p[:, 1, 1]
        return np.sqrt((a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b ** 2))

    def __call__(self, o, memory, spread=None):
        """One decision: the told pose's step (o's pos, heading: the heading's fix's) predicted, the plates seen and a
        charge started read; returns o with the filter's pose and the sightings it refused taken away (which,
        mat_which -1), and leaves the filter's marks in memory.food (memory.known's plates)."""
        from spider import forage2d
        pos, heading = np.asarray(o["pos"], float), np.asarray(o["heading"], float)
        n = self.n
        spread = np.full(n, HEADING_SD) if spread is None else np.asarray(spread, float)
        if self.last is None:
            self.mean[:, :2] = pos
            self.last = pos.copy()
            self.p[:, :BASE, :BASE] = 0.0
            self.p[:, 2, 2] = spread ** 2
            self.p[:, 3, 3] = SCALE_SD ** 2
            for k in range(self.limit):
                self.p[:, BASE + 2 * k, BASE + 2 * k] = self.p[:, BASE + 1 + 2 * k, BASE + 1 + 2 * k] = UNKNOWN
        step, perp = turned(pos - self.last, self.mean[:, 2])
        self.last = pos.copy()
        walked = np.linalg.norm(step, axis=1)
        before = self.mean[:, 2].copy()
        gain = 1.0 + self.mean[:, 3]
        self.mean[:, :2] += gain[:, None] * step
        # p = F p F.T with F the identity but d(position)/d(heading's error) = (1 + s) perp, d(position)/d(s) = step.
        for j in range(2):
            a, b = gain * perp[:, j], step[:, j]
            self.p[:, j, :] += a[:, None] * self.p[:, 2, :] + b[:, None] * self.p[:, 3, :]
        for j in range(2):
            a, b = gain * perp[:, j], step[:, j]
            self.p[:, :, j] += a[:, None] * self.p[:, :, 2] + b[:, None] * self.p[:, :, 3]
        q = Q_WALK * walked
        self.p[:, 0, 0] += q
        self.p[:, 1, 1] += q
        self.p[:, 2, 2] += Q_TURN * walked
        if SCALE_SD > 0:
            self.p[:, 3, 3] += Q_SCALE * walked
        predicted = self.mean[:, :2].copy()
        # Plates the memory knows from the start (forage2d.run's known) or knew before the filter: as sure as the
        # position.
        fresh = memory.known & ~self.known
        for r, k in zip(*np.nonzero(fresh)):
            w = memory.food[r, k, :2] - self.mean[r, :2]
            _start(self.mean[r], self.p[r], k, w, np.zeros(2), np.eye(2) * NEAREST ** 2)
            self.known[r, k] = True
        out = dict(o)
        self.decision += 1
        self.now = now = float(o.get("time", self.decision))
        self.which = {}
        if self.belief is not None:
            self.belief.begin(self, heading, o.get("reading"), o.get("sonar_fresh"))
        for key in ("which", "mat_which"):
            if key not in o:
                continue
            which = np.asarray(o[key], np.int64)
            prefix = "" if key == "which" else "mat_"
            rows = np.flatnonzero(which >= 0)
            if self.belief is not None and "frame_fresh" in o:
                rows = rows[np.asarray(o["frame_fresh"], bool)[rows]]
            self.which[key] = np.full(n, -1, np.int64)
            if not len(rows):
                out[key] = self.which[key].copy()
                continue
            cam = heading + np.asarray(o.get("pan", np.zeros(n)), float)
            bearing = np.asarray(o[prefix + "bearing"], float)[rows]
            ys, rs = reading(forage2d.CAMERA_X, heading[rows], cam[rows], bearing, np.asarray(o[prefix + "distance"],
                                                                                             float)[rows])
            ws, perps = turned(ys, self.mean[rows, 2])
            c, s_ = np.cos(self.mean[rows, 2]), np.sin(self.mean[rows, 2])
            rot = np.stack([np.stack([c, -s_], -1), np.stack([s_, c], -1)], -2)
            rs = rot @ rs @ np.swapaxes(rot, 1, 2)
            ws = np.ascontiguousarray(ws)
            # The world's which says only that a mat is seen: the filter finds which one it is.
            ks = np.full(len(rows), -1, np.int64)
            perps, rs = np.ascontiguousarray(perps), np.ascontiguousarray(rs)
            if self.belief is None:
                _associate(self.mean, self.known, self.first, self.count, self.seen_last, self.call, rows, ws, now,
                           self.decision, ks, self.merge, self.confirm, EXPIRE, self.p, perps, rs, self.possible)
            else:
                for i, q in enumerate(rows):
                    ks[i] = self.belief.associate(self, key, q, ws[i], perps[i], rs[i])
            used = np.zeros(len(rows), bool)
            _sightings(self.mean, self.p, self.known, self.rejects, rows, ks, ws, perps, rs, used, self.moved)
            if self.belief is not None:
                for i in np.flatnonzero(used):
                    self.belief.remember(self, rows[i], ks[i])
            self.mended[rows[used]] += 1
            self.refused[rows[(ks >= 0) & ~used]] += 1
            self.tentative[rows[ks < 0]] += 1
            self.which[key][rows[used]] = ks[used]
            out[key] = self.which[key].copy()
        # Lying on a plate as the body senses it (docked: a contact), or as the flat world charges it; not the real
        # robot's charge counted from where the filter believes it lies (live_brain's), which would confirm the
        # filter by itself.
        evidence = "docked" if "docked" in o else "charging"
        if evidence in o:
            charging = np.asarray(o[evidence]) > 0
            for r in np.flatnonzero(charging & ~self.charging & self.known.any(axis=1)):
                marks = self.mean[r, BASE:].reshape(-1, 2)
                d = np.where(self.known[r], np.linalg.norm(marks - self.mean[r, :2], axis=1), np.inf)
                k = int(d.argmin())
                if d[k] < LIE_REACH:
                    _update(self.mean[r], self.p[r], k, np.zeros(2), np.zeros(2), np.eye(2) * LIE ** 2)
            self.charging = charging
        # What the readings moved the pose by: the body's model (fast_reflex.step's surprise and gains) must see only
        # the walk, so its last pose moves by as much (FastReflex.__call__).
        self.jump = self.mean[:, :2] - predicted
        self.turn = self.mean[:, 2] - before
        out["pos"] = self.mean[:, :2].copy()
        out["heading"] = heading + self.mean[:, 2]
        both = memory.known & self.known
        marks = self.mean[:, BASE:].reshape(n, self.limit, 2)
        memory.food[:, :, :2] = np.where(both[..., None], marks, memory.food[:, :, :2])
        return out
