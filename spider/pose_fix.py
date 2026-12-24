"""The heading fixed by the walls (experiment 217): every flat's walls run along two axes at a right angle, so a piece of
wall the camera's rays meet tells the heading to a quarter turn. PoseFix takes the dead-reckoned pose a brain is told
(forage2d's SPIDER_ODOMETRY) and gives it back mended: each decision three neighbouring rays whose ends lie on a line
(a piece of straight wall) say how far the heading is off the nearest axis; the fix turns its correction a share GAIN
of that way, and the position is summed from the odometry's steps turned by the correction. The axes are the map's
(the start's frame is the flat's here; the real robot would take them from its first walls). The position's own errors
(the steps' scale, the creep) are not fixed."""

import math

import numpy as np

GAIN = 0.1
# A piece of wall: three rays' ends within FLAT m of their line, at least SPAN m long, not off an axis by more than
# OFF (a larger turn is a post's round side or a slanted thing, more likely than a heading that far off). The measured
# camera's errors (forage2d.MEASURED_PLACE, 17 % by place) bend the walls it sees: a piece is within 8° of the true
# axis about a third of the time, the rest spread wide; GAIN and OFF are those that held the heading best on such
# pieces (a film's rays, flat 5, 64 robots, 1200 s, replayed against a drift of 0.08°/s while awake: within 6° half
# the time, 20° nine in ten, off by more than 45° 3 % of the time; with no fix 33°, 95° and 40 %).
FLAT = 0.03
SPAN = 0.2
OFF = math.radians(30.0)


class PoseFix:
    def __init__(self, n):
        self.correction = np.zeros(n)
        self.pos = None
        self.last = None
        self.pieces = np.zeros(n, np.int64)

    def __call__(self, o):
        from spider import forage2d
        pos, heading = np.asarray(o["pos"], float), np.asarray(o["heading"], float)
        if self.pos is None:
            self.pos, self.last = pos.copy(), pos.copy()
        c, s = np.cos(self.correction), np.sin(self.correction)
        d = pos - self.last
        self.pos = self.pos + np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)
        self.last = pos.copy()
        if "walls" in o:
            self.mend(np.asarray(o["walls"], float), heading + self.correction + np.asarray(o.get("pan", 0.0)),
                      forage2d)
        out = dict(o)
        out["pos"], out["heading"] = self.pos.copy(), heading + self.correction
        if "normal" in o:
            out["normal"] = forage2d.turned(np.asarray(o["normal"], float), self.correction)
        return out

    def mend(self, walls, look, forage2d):
        if walls.shape[1] != forage2d.WALL_RAYS:
            return
        angles = look[:, None] + forage2d.WALL_ANGLES[None]
        ends = walls[..., None] * np.stack([np.cos(angles), np.sin(angles)], -1)
        good = (walls > forage2d.WALL_NEAR[None] + 0.02) & (walls < forage2d.WALL_REACH - 0.05)
        votes, count = np.zeros(len(walls), complex), np.zeros(len(walls))
        for k in range(forage2d.WALL_RAYS - 2):
            q = ends[:, k:k + 3]
            centred = q - q.mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", centred, centred)
            values, vectors = np.linalg.eigh(cov)
            along = vectors[:, :, 1]
            span = np.linalg.norm(q[:, 2] - q[:, 0], axis=1)
            off = (np.arctan2(along[:, 1], along[:, 0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4
            ok = good[:, k:k + 3].all(axis=1) & (np.sqrt(np.maximum(values[:, 0], 0) / 3) < FLAT) & (span > SPAN) \
                & (np.abs(off) < OFF)
            votes += np.where(ok, np.exp(4j * off), 0)
            count += ok
        seen = count > 0
        off = np.angle(votes) / 4
        self.correction = np.where(seen, self.correction - GAIN * off, self.correction)
        self.pieces += seen
