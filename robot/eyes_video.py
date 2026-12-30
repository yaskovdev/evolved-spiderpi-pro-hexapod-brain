#!/usr/bin/env python3
"""
The world through the brain's senses (wiki experiment 77): turns a film of the claw camera (camera_probe.py film) into
a video with, beside each frame, what an evolved forager with camera walls would sense then: the WALL_RAYS distances
to the walls across the camera's field (spider/forage2d.py wall_ranges), here measured from the frame, and the sonar;
and the map the reflex brain makes of them (BrainMap): what it holds as free and as walls, what its camera has not
looked at yet (the nearest such block is where it would explore) and its four senses of danger around the body. The
robot's pose there is its odometry: the gyro's turning and the commands forward at SPEED.

    python robot/eyes_video.py film.npz eyes.mp4 [h=0.39] [pitch=16.9] [tilt=1] [detector=seg]

Each ray's distance is where the floor ends in the frame's column for that ray: the floor is told by its colour, as
beside the claws (Lab, Mahalanobis distance), the tape strips on it counted as floor (detector=seg: SegFormer's floor,
the colour's only nearer than 0.8 m, robot/floor_seg.py); the row where it ends gives the distance on a flat floor seen
from the camera's height h (m) and pitch (degrees down), as calibrated on the taped floor
(captures/camera-20261213/tape_geometry.py; 0.39 m and 16.9° for the arm at 550:91:450). With tilt=1 the pitch follows
the body's, from the accelerometer (smoothed). A ray whose floor ends beyond WALL_REACH, or at the horizon, sees
nothing; one with no floor in sight says only that the wall is nearer than the frame's lowest floor.
"""
import json
import math
import sys

import cv2
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from spider.forage2d import CAMERA_X, FIELD, WALL_RAYS, WALL_REACH
from spider.planner2d import BLOCK, CELL, FREE, LIMIT, OBSTACLE, OCCUPIED, UNLOOKED
from spider.world2d import DECIDE, RADIUS, SONAR_MAX, SONAR_X

F = 505.0
CX, CY = 320, 240
# The claws hide the floor below this row in the middle columns.
CLAWS = (370, 200, 460)
PANEL = 480
SCALE = 100  # px per m in the top view
# The brain's map: VIEW m either side of where the robot started, drawn PANEL px wide.
VIEW = 3.0
# The real walk's speed (m/s) at the full command forward, from the sonar walking to a bin (film of 2026-12-13).
SPEED = 0.15


def lab_of(frame):
    return cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2Lab).astype(np.float32)


def patches(lab):
    """The floor beside the claws, where it nearly always is."""
    h = lab.shape[0]
    return np.concatenate([lab[h - 80:h - 30, 40:200].reshape(-1, 3), lab[h - 80:h - 30, 440:600].reshape(-1, 3)])


def floor_model(frames):
    """The floor's colour over the whole film (mean, inverse covariance): the patches beside the claws of every
    frame, without the 20 % least like the rest (a shadow or an obstacle beside the claws in some frames)."""
    pixels = np.concatenate([patches(lab_of(cv2.imdecode(f, cv2.IMREAD_COLOR)))[::7] for f in frames[::3]])
    mu, cov = np.median(pixels, 0), np.cov(pixels.T)
    for _ in range(2):
        diff = pixels - mu
        d = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
        kept = pixels[d < np.percentile(d, 80)]
        mu, cov = kept.mean(0), np.cov(kept.T) + np.eye(3) * 4
    return mu, np.linalg.inv(cov)


def floor_mask(frame, model):
    lab = lab_of(frame)
    mu, inverse = model
    diff = lab - mu
    floor = np.einsum("hwi,ij,hwj->hw", diff, inverse, diff) < 16
    # Tape: brighter than the floor around it and greyer.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    s, v = hsv[..., 1], hsv[..., 2]
    tape = (v > cv2.blur(v, (61, 61)) + 12) & (s < cv2.blur(s, (61, 61)) - 8) & (lab[..., 0] > mu[0])
    m = (floor | tape).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def floor_distance(row, h, pitch):
    a = math.atan((row - CY) / F) + pitch
    return h / math.tan(a) if a > 0 else math.inf


def floor_ends(m, gap, horizon):
    """Per column of the floor mask m: the row where the floor going up from the frame's foot ends (over gaps up to
    gap px), and whether no floor is in sight there at all (the row is then the foot's)."""
    width = m.shape[1]
    floor = cv2.blur(m.astype(np.float32), (3, 1)) > 0.5
    x = np.arange(width)
    bottom = np.where((CLAWS[1] <= x) & (x <= CLAWS[2]), CLAWS[0], m.shape[0] - 1)
    bound = ~floor[bottom, x]
    row = bottom.copy()
    for r in range(m.shape[0] - 2, max(int(math.floor(horizon)), -1), -1):
        go = ~bound & (r < bottom) & (r + 1 > horizon) & (row - (r + 1) <= gap) & floor[r]
        row[go] = r
    return row, bound


def sector_rays(m, gap, h, pitch, sector):
    """rays with each ray the nearest thing anywhere in its sector (forage2d.WALL_SECTOR, sub_angles' span) at least
    a sub-ray's spacing wide (narrower: the mask's specks), as the model's sector of sub-rays reads it."""
    return sector_details(m, gap, h, pitch, sector)[0]


def sector_details(m, gap, h, pitch, sector):
    """The same rays, their winning column slices and the per-column data before sector reduction."""
    horizon = CY - F * math.tan(pitch)
    row, bound = floor_ends(m, gap, horizon)
    x = np.arange(m.shape[1])
    angle = np.arctan((CX - x) / F)
    with np.errstate(divide="ignore"):
        d = np.array([floor_distance(r, h, pitch) for r in row]) / np.cos(angle)
    nothing = (d >= WALL_REACH) | (row <= horizon + 1)
    d = np.where(nothing, np.inf, d)
    step = 2 * FIELD / (WALL_RAYS - 1)
    k = max(1, int(round(F * math.tan(step / sector))))
    # The nearest a thing k columns wide can be: each window's farthest column, the window counted in the sector its
    # middle column lies in (a thing on the border between two is in both, as the model's sub-rays either side hit it).
    windows = np.lib.stride_tricks.sliding_window_view(d, k).max(axis=1)
    blind = np.lib.stride_tricks.sliding_window_view(bound, k).all(axis=1)
    out, winners = [], []
    for a in np.linspace(-FIELD, FIELD, WALL_RAYS):
        lo = int(round(CX - F * math.tan(min(a + step / 2, FIELD))))
        hi = int(round(CX - F * math.tan(max(a - step / 2, -FIELD))))
        lo, hi = max(lo - k // 2, 0), min(hi - k // 2, len(windows) - 1)
        j = lo + int(np.argmin(windows[lo:hi + 1]))
        winners.append(slice(j, j + k))
        c = j + int(np.argmax(d[j:j + k]))
        dist = float(windows[j])
        out.append((a, c, int(row[c]), min(dist, WALL_REACH), bool(blind[j]), not math.isfinite(dist)))
    return out, winners, row, bound, d


def rays(frame, h, pitch, model, sector=1):
    """Per ray (left first, as in the simulation: angles from FIELD to -FIELD... reversed below): the row where the
    floor ends, the distance and whether it is only an upper bound (no floor in sight). The floor is the film's colour
    model's (floor_model), or a detector's (mask(frame, pitch); floor_seg.Learned), going on over gaps up to its gap
    px. sector above 1 (forage2d.WALL_SECTOR): each ray the nearest thing in its sector (sector_rays), else along its
    middle line."""
    m, gap = (model.mask(frame, pitch), model.gap) if hasattr(model, "mask") else (floor_mask(frame, model), 0)
    return mask_rays(m, gap, h, pitch, sector)


def mask_rays(m, gap, h, pitch, sector):
    """Read either thin rays or sectors from the same floor segmentation."""
    if sector > 1:
        return sector_rays(m, gap, h, pitch, sector)
    out = []
    horizon = CY - F * math.tan(pitch)
    for a in np.linspace(-FIELD, FIELD, WALL_RAYS):
        # Positive angles are to the left, the frame's lower columns.
        x = int(round(CX - F * math.tan(a)))
        x = min(max(x, 3), m.shape[1] - 4)
        column = m[:, x - 3:x + 4].mean(1) > 0.5
        bottom = CLAWS[0] if CLAWS[1] <= x <= CLAWS[2] else m.shape[0] - 1
        row, bound = bottom, True
        if column[bottom]:
            bound, r = False, bottom
            while r > max(horizon, 0) and row - r <= gap:
                r -= 1
                if column[r]:
                    row = r
        d = floor_distance(row, h, pitch) / math.cos(a)
        out.append((a, x, row, min(d, WALL_REACH), bound, d >= WALL_REACH or row <= horizon + 1))
    return out


def body_pitch(log, start):
    """Times and the body's pitch (rad, nose down positive) from the accelerometer, smoothed over 0.4 s."""
    t, p = [], []
    for row in log:
        if row[3]:
            ax, ay, az = row[3][:3]
            t.append(start + row[0])
            p.append(-math.atan2(ay, az))
    p = np.array(p)
    k = 10
    smooth = np.convolve(np.pad(p, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    return np.array(t), smooth - np.median(smooth)


class BrainMap:
    """The reflex's map (spider/fast_reflex.py), fed as on the robot: every DECIDE s the sonar's echo and the camera's
    rays put in at the robot's pose from its odometry; also what the camera has looked at (the frontier, exp76's
    occlusion included) and the four senses of danger the brain reads off the map."""

    def __init__(self):
        self.cells = round(2 * VIEW / CELL)
        self.grid = np.zeros((self.cells, self.cells))
        self.looked = np.zeros((self.cells, self.cells), bool)
        self.danger = np.zeros(4)
        self.frontier = None

    def cell(self, x, y):
        i, j = math.floor((x + VIEW) / CELL), math.floor((y + VIEW) / CELL)
        return (i, j) if 0 <= i < self.cells and 0 <= j < self.cells else None

    def add(self, x, y, value):
        k = self.cell(x, y)
        if k is not None:
            self.grid[k] = min(max(self.grid[k] + value, -LIMIT), LIMIT)

    def ray(self, ox, oy, a, d, reach):
        for q in range(len(np.arange(0.0, reach, CELL / 2))):
            r = q * CELL / 2
            if r < d - CELL:
                self.add(ox + r * math.cos(a), oy + r * math.sin(a), FREE)
        if d < reach - 0.1:
            self.add(ox + d * math.cos(a), oy + d * math.sin(a), OCCUPIED)

    def update(self, x, y, hd, sonar, found):
        if sonar is not None:
            self.ray(x + SONAR_X * math.cos(hd), y + SONAR_X * math.sin(hd), hd, min(sonar, SONAR_MAX), SONAR_MAX)
        ex, ey = x + CAMERA_X * math.cos(hd), y + CAMERA_X * math.sin(hd)
        for a, _, _, d, bound, _ in found:
            if not bound:
                self.ray(ex, ey, hd + a, d, WALL_REACH)
        for ax, ay in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            self.add(x + ax * (RADIUS - CELL), y + ay * (RADIUS - CELL), 2 * FREE)
        for a in np.linspace(-FIELD, FIELD, WALL_RAYS):
            for q in range(len(np.arange(0.0, WALL_REACH, CELL / 2))):
                k = self.cell(ex + q * CELL / 2 * math.cos(hd + a), ey + q * CELL / 2 * math.sin(hd + a))
                if k is None:
                    break
                self.looked[k] = True
                if self.grid[k] > OBSTACLE:
                    break
        for q in range(4):
            danger = 0.0
            for spread in (0.0, -0.4, 0.4):
                a = hd + spread + q * 0.5 * math.pi
                k = self.cell(x + (RADIUS + 0.1) * math.cos(a), y + (RADIUS + 0.1) * math.sin(a))
                danger = max(danger, max(self.grid[k], 0.0) / LIMIT if k else 1.0)
            self.danger[q] = danger
        blocks = self.looked.reshape(self.cells // BLOCK, BLOCK, self.cells // BLOCK, BLOCK).sum((1, 3))
        centres = (np.arange(self.cells // BLOCK) + 0.5) * BLOCK * CELL - VIEW
        bi, bj = np.nonzero(blocks < UNLOOKED * BLOCK * BLOCK)
        if len(bi):
            d = np.hypot(centres[bi] - x, centres[bj] - y)
            self.frontier = (centres[bi[d.argmin()]], centres[bj[d.argmin()]])
        else:
            self.frontier = None

    def draw(self, x, y, hd, trail):
        px = PANEL / (2 * VIEW)

        def at(u, v):
            # Up the panel is the robot's first heading (x), left is y.
            return int(PANEL / 2 - v * px), int(PANEL / 2 - u * px)

        image = np.zeros((self.cells, self.cells, 3), np.uint8)
        image[:] = (34, 34, 34)
        image[self.looked] = (70, 70, 70)
        free = self.grid < 0
        shade = (70 + 150 * np.clip(-self.grid / LIMIT, 0, 1)).astype(np.uint8)
        image[free] = np.stack([shade, shade, shade], -1)[free]
        occupied = self.grid > 0
        image[occupied] = np.where((self.grid > OBSTACLE)[..., None], (40, 40, 255), (40, 120, 200))[occupied]
        # Cell (i, j) is at x = i, y = j: up the panel is x, left is y.
        panel = cv2.resize(np.ascontiguousarray(image[::-1, ::-1]), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        for k in range(1, len(trail)):
            cv2.line(panel, at(*trail[k - 1]), at(*trail[k]), (0, 160, 160), 1)
        if self.frontier is not None:
            fx, fy = self.frontier
            half = BLOCK * CELL / 2
            cv2.rectangle(panel, at(fx + half, fy + half), at(fx - half, fy - half), (0, 220, 255), 2)
            cv2.arrowedLine(panel, at(x, y), at(fx, fy), (0, 220, 255), 1, tipLength=0.05)
        cv2.circle(panel, at(x, y), int(RADIUS * px), (230, 230, 230), 1)
        cv2.line(panel, at(x, y), at(x + RADIUS * math.cos(hd), y + RADIUS * math.sin(hd)), (255, 255, 255), 3)
        for q in range(4):
            a = hd + q * 0.5 * math.pi
            c = self.danger[q]
            cv2.circle(panel, at(x + (RADIUS + 0.1) * math.cos(a), y + (RADIUS + 0.1) * math.sin(a)), 5,
                       (0, int(255 * (1 - c)), int(255 * c)), -1)
        cv2.putText(panel, "the brain's map (each 1 s)", (8, 16), 0, 0.45, (220, 220, 220), 1)
        cv2.putText(panel, "free", (8, PANEL - 30), 0, 0.4, (200, 200, 200), 1)
        cv2.putText(panel, "wall", (44, PANEL - 30), 0, 0.4, (40, 40, 255), 1)
        cv2.putText(panel, "unsure", (82, PANEL - 30), 0, 0.4, (40, 120, 200), 1)
        cv2.putText(panel, "looked at", (136, PANEL - 30), 0, 0.4, (130, 130, 130), 1)
        cv2.putText(panel, "nearest unexplored", (214, PANEL - 30), 0, 0.4, (0, 220, 255), 1)
        cv2.putText(panel, "danger ahead/left/behind/right " + " ".join(f"{d:.2f}" for d in self.danger),
                    (8, PANEL - 10), 0, 0.4, (200, 200, 200), 1)
        cv2.line(panel, (PANEL - 70, 30), (PANEL - 70 + int(px), 30), (200, 200, 200), 2)
        cv2.putText(panel, "1 m", (PANEL - 62, 24), 0, 0.4, (200, 200, 200), 1)
        return panel


def odometry(log, start):
    """Times and poses (x, y, heading; m, rad) from the walk's log: the heading from the gyro, the position from the
    commands forward at SPEED."""
    t, poses = [], []
    x = y = hd = 0.0
    last = None
    for row in log:
        now = start + row[0]
        if last is not None:
            dt = now - last
            if row[3]:
                hd += math.radians(row[3][5]) * dt
            ahead = row[5][1]
            x += SPEED * ahead * math.cos(hd) * dt
            y += SPEED * ahead * math.sin(hd) * dt
        last = now
        t.append(now)
        poses.append((x, y, hd))
    return np.array(t), np.array(poses)


def draw(frame, found, sonar, h, pitch):
    view = frame.copy()
    horizon = int(CY - F * math.tan(pitch))
    cv2.line(view, (0, horizon), (639, horizon), (255, 255, 0), 1)
    panel = np.full((PANEL, PANEL, 3), 24, np.uint8)
    origin = (PANEL // 2, PANEL - 40)
    for r in (1, 2, 3, 4):
        cv2.circle(panel, origin, r * SCALE, (60, 60, 60), 1)
        cv2.putText(panel, f"{r} m", (origin[0] + 4, origin[1] - r * SCALE - 4), 0, 0.4, (110, 110, 110), 1)
    for a in (-FIELD, FIELD):
        end = (int(origin[0] - 2.2 * SCALE * math.sin(a)), int(origin[1] - 2.2 * SCALE * math.cos(a)))
        cv2.line(panel, origin, end, (70, 70, 70), 1)
    if sonar is not None and sonar < SONAR_MAX:
        cv2.ellipse(panel, origin, (int(sonar * SCALE),) * 2, -90, -12, 12, (0, 200, 255), 3)
    for a, x, row, d, bound, nothing in found:
        colour = (110, 110, 110) if nothing else (80, 80, 255) if bound else (80, 255, 80)
        cv2.line(view, (x, 479), (x, row), colour, 1)
        if not nothing:
            cv2.circle(view, (x, row), 5, colour, -1)
        end = (int(origin[0] - d * SCALE * math.sin(a)), int(origin[1] - d * SCALE * math.cos(a)))
        cv2.line(panel, origin, end, colour, 2)
        if not nothing:
            cv2.circle(panel, end, 4, colour, -1)
    cv2.rectangle(panel, (origin[0] - 12, origin[1] - 8), (origin[0] + 12, origin[1] + 14), (200, 200, 200), -1)
    # The brain's inputs as it gets them: the sonar over SONAR_MAX and each ray over WALL_REACH, left to right.
    values = [("sonar", (sonar if sonar is not None else SONAR_MAX) / SONAR_MAX)] + \
             [(f"{math.degrees(a):+.0f}", d / WALL_REACH) for a, _, _, d, _, _ in reversed(found)]
    y = 12
    cv2.putText(panel, "inputs", (8, y + 4), 0, 0.4, (200, 200, 200), 1)
    for i, (name, v) in enumerate(values):
        x0 = 60 + i * 52
        cv2.rectangle(panel, (x0, y - 6), (x0 + int(46 * min(v, 1)), y + 6),
                      (0, 200, 255) if i == 0 else (80, 255, 80), -1)
        cv2.putText(panel, f"{v:.2f}", (x0, y + 20), 0, 0.38, (220, 220, 220), 1)
    cv2.putText(panel, "sonar " + (f"{sonar:.2f} m" if sonar is not None else "-"), (8, PANEL - 8), 0, 0.45,
                (0, 200, 255), 1)
    cv2.putText(panel, "charger: not in sight", (250, PANEL - 8), 0, 0.45, (160, 160, 160), 1)
    return np.hstack([view, panel])


def main(film, out, h=0.39, pitch=16.9, tilt=True, detector="colour"):
    data = np.load(film, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    times, frames = data["times"], data["frames"]
    log, start = meta["log"], meta["start"] or times[0]
    sonar_t = np.array([start + row[0] for row in log if row[4] is not None])
    sonar_v = [row[4] if row[4] < 60 else None for row in log if row[4] is not None]
    pitch_t, pitch_v = body_pitch(log, start)
    rate = (len(times) - 1) / (times[-1] - times[0])
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), rate, (640 + 2 * PANEL, 480))
    centre = []
    if detector == "seg":
        import floor_seg

        model = floor_seg.Learned(frames, h=h)
    else:
        model = floor_model(frames)
    odo_t, odo = odometry(log, start)
    brain_map, decided, trail = BrainMap(), -math.inf, []
    for t, jpeg in zip(times, frames):
        frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        p = math.radians(pitch) + (float(np.interp(t, pitch_t, pitch_v)) if tilt and len(pitch_t) else 0.0)
        found = rays(frame, h, p, model)
        k = np.searchsorted(sonar_t, t) - 1
        sonar = sonar_v[k] if k >= 0 else None
        centre.append((t - times[0], found[WALL_RAYS // 2][3], sonar))
        x, y, hd = (float(np.interp(t, odo_t, odo[:, i])) for i in range(3))
        if t >= decided + DECIDE:
            decided = t
            brain_map.update(x, y, hd, sonar, found)
            trail.append((x, y))
        writer.write(np.hstack([draw(frame, found, sonar, h, p), brain_map.draw(x, y, hd, trail + [(x, y)])]))
    writer.release()
    return centre


if __name__ == "__main__":
    given = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[3:] if "=" in a}
    main(sys.argv[1], sys.argv[2], float(given.get("h", 0.39)), float(given.get("pitch", 16.9)),
         given.get("tilt", "1") == "1", given.get("detector", "colour"))
