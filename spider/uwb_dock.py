"""Can the robot lie on a charging mat by UWB ranges alone (experiment 214)? A model apart from the flats: open floor,
the robot starts 1 to 3 m from the dock (a DWM3000 under the mat's centre) and knows only its ranges to it (10 a
second, through the height between the antennas, with a bias and noise), its heading by the gyro (an offset error) and
its steps counted (a scale error and the gait's drift). A hand-made walker: it walks a short L, fits the dock's place
and the ranges' bias to all ranges and its counted path (least squares), walks to the fit refitting each second and
lies down there. Within the mat's tolerance e (the disc's radius) it charges; if not, it gets up, walks off sideways
and back for other directions and tries again, at most --seconds.

    python -m spider.uwb_dock --mat 0.04 0.09 0.20 --sigma 0.02 0.05 0.10 [--dh 0.15] [--trials 1000] [--png FILE]

prints, for each mat and sigma, the share charged on the first lie and within three, the seconds to charge (median,
90th percentile) and the belly's miss on the first lie (median, 90th).
"""
import argparse
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from spider import world2d
from spider.forage2d import SIT, WAKE

DT = 0.1
# The real robot on the parquet (wiki Robot-sessions, 12.12): forward 0.150 m/s; turning about 30 degrees a second.
FORWARD = 0.15
TURN = math.radians(30.0)
RANGES = round(1 / DT)
# The walker: the L it starts with, the trip off sideways after a miss, when it calls the fit under it.
LEG = 0.6
ASIDE = 0.4
ARRIVE = 0.02
CHECK = 1.0


def fit(belief, extra, ranges, dh, start, sigma, priors):
    """
    The dock's place (x, y), the ranges' bias and the counted path's own errors that best explain the ranges, by
    weighted Gauss-Newton from each start. Each range i was taken where the robot counted belief[i]; it truly was at
    belief[i] + extra[i] @ e, extra[i] the 2 x m terms that move with each error e (the step's scale, the gyro's
    offset, the creep forward and sideways): ranges = sqrt(|true - dock|^2 + dh^2) + bias + noise of sigma. The bias
    and the errors are held near 0 by priors (their sigmas). Returns the parameters of the least cost:
    (x, y, bias, *errors).
    """
    m = extra.shape[2]
    w = 1.0 / max(sigma, 0.005)
    prior = np.diag(1.0 / np.asarray(priors, dtype=float))
    best, cost = None, math.inf
    for s in start:
        p = np.zeros(3 + m)
        p[:2] = s
        for _ in range(20):
            true = belief + extra @ p[3:]
            dx, dy = true[:, 0] - p[0], true[:, 1] - p[1]
            rho = np.sqrt(dx * dx + dy * dy + dh * dh)
            res = np.concatenate([w * (rho + p[2] - ranges), prior @ p[2:]])
            ux, uy = dx / rho, dy / rho
            jac = np.zeros((len(ranges), 3 + m))
            jac[:, 0], jac[:, 1], jac[:, 2] = -ux, -uy, 1.0
            jac[:, 3:] = ux[:, None] * extra[:, 0, :] + uy[:, None] * extra[:, 1, :]
            jac = np.vstack([w * jac, np.hstack([np.zeros((1 + m, 2)), prior])])
            step = np.linalg.lstsq(jac, -res, rcond=None)[0]
            p += step
            if np.abs(step).max() < 1e-5:
                break
        c = float(res @ res)
        if c < cost:
            best, cost = p.copy(), c
    return best


class Trial:
    """One robot and one dock at the origin: the true pose, the counted one and the ranges taken."""

    def __init__(self, seed, sigma, dh, scale, bias, heading, lying):
        rng = self.rng = np.random.default_rng([seed, 214])
        distance, bearing = rng.uniform(1.0, 3.0), rng.uniform(-math.pi, math.pi)
        self.pose = np.array([distance * math.cos(bearing), distance * math.sin(bearing), rng.uniform(-math.pi, math.pi)])
        # The counted pose starts as the true one: the frame is the robot's own, the dock unknown in it.
        self.belief = self.pose.copy()
        self.offset = heading * rng.standard_normal()
        self.gains = 1 + scale * rng.standard_normal(2)
        self.drift = rng.standard_normal(3) * math.sqrt(math.pi / 2) * np.array(
            [world2d.TURN_DRIFT, world2d.FORWARD_DRIFT, world2d.SIDE_DRIFT])
        self.bias = bias * rng.standard_normal()
        self.sigma, self.dh, self.lying = sigma, dh, lying
        self.points, self.ranges, self.extra = [], [], []
        # The terms the counted path's errors move it by: the counted displacement (scale), its perpendicular (the
        # gyro's offset), and the time walked along the heading and across it (the creep).
        self.origin = self.belief[:2].copy()
        self.walked = np.zeros(2)
        self.across = np.zeros(2)
        self.time = 0.0

    def tick(self, forward, turn):
        """DT of walking (forward m/s, turn rad/s; both zero: still, not even the drift)."""
        x, y, h = self.pose
        if forward or turn:
            f = forward * self.gains[0] + self.drift[1]
            self.pose = np.array([x + f * DT * math.cos(h) - self.drift[2] * DT * math.sin(h),
                                  y + f * DT * math.sin(h) + self.drift[2] * DT * math.cos(h),
                                  h + (turn * self.gains[1] + self.drift[0]) * DT])
            # The gyro reads the turn (less its offset error); the steps are counted at the nominal speed.
            bh = self.pose[2] + self.offset
            self.belief = self.belief + [forward * DT * math.cos(bh), forward * DT * math.sin(bh), 0.0]
            self.belief[2] = bh
            self.walked += DT * np.array([math.cos(bh), math.sin(bh)])
            self.across += DT * np.array([-math.sin(bh), math.cos(bh)])
        self.range()

    def range(self):
        """DT passes and a range is taken (RANGES a second: one each DT)."""
        self.time += DT
        rho = math.sqrt(self.pose[0] ** 2 + self.pose[1] ** 2 + self.dh ** 2)
        self.points.append(self.belief[:2].copy())
        self.extra.append(self.terms())
        self.ranges.append(rho + self.bias + self.sigma * self.rng.standard_normal())

    def terms(self):
        """The 2 x 4 terms (scale, gyro offset, creep forward, creep sideways) where the robot counts it is now."""
        d = self.belief[:2] - self.origin
        return np.column_stack([d, [d[1], -d[0]], self.walked, self.across])

    def still(self, seconds):
        for _ in range(int(round(seconds / DT))):
            self.range()

    def go(self, target, refit=None, limit=math.inf):
        """Walk (by the counted pose) to target: turn to face it, then forward; refit(self) each second may move it."""
        start = self.time
        while self.time - start < limit:
            if refit is not None and int(round((self.time - start) / DT)) % 10 == 0 and self.time > start:
                target = refit(self)
            dx, dy = target[0] - self.belief[0], target[1] - self.belief[1]
            d = math.hypot(dx, dy)
            if d < ARRIVE:
                return target
            err = math.remainder(math.atan2(dy, dx) - self.belief[2], math.tau)
            if abs(err) > 0.2:
                self.tick(0.0, math.copysign(min(TURN, abs(err) / DT), err))
            else:
                self.tick(min(FORWARD, d / DT), err / DT * 0.5)
        return target


def trial(seed, mat, sigma, dh, scale, bias, heading, lying, seconds):
    """One approach: (lies until it charged or 0, seconds to charge or nan, the first lie's miss)."""
    t = Trial(seed, sigma, dh, scale, bias, heading, lying)
    bias_sigma = max(bias, 0.005)

    creep = math.sqrt(math.pi / 2) * max(world2d.FORWARD_DRIFT, world2d.SIDE_DRIFT)
    priors = [max(bias, 0.005), max(scale, 0.005), max(heading, math.radians(0.5)), creep, creep]

    def where(tr):
        """Where to stand, counted: the dock's fit less where the errors say the robot truly is off its count."""
        pts, rs, ex = np.array(tr.points), np.array(tr.ranges), np.array(tr.extra)
        here = tr.belief[:2]
        r = max(math.sqrt(max(rs[-RANGES:].mean() ** 2 - dh * dh, 0.0)), 0.05)
        start = [here + r * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, math.tau, 12, endpoint=False)]
        p = fit(pts, ex, rs, dh, start, sigma, priors)
        return p[:2] - tr.terms() @ p[3:]

    h = t.belief[2]
    t.go(t.belief[:2] + LEG * np.array([math.cos(h), math.sin(h)]))
    h += math.pi / 2
    t.go(t.belief[:2] + LEG * np.array([math.cos(h), math.sin(h)]))
    lies, first_miss = 0, math.nan
    while t.time < seconds:
        target = t.go(where(t), refit=where, limit=seconds - t.time)
        t.go(target)
        t.still(SIT)
        # Lying down the belly lands where it stood, give or take; the counted pose does not know by how much.
        t.pose[:2] += lying * t.rng.standard_normal(2)
        lies += 1
        miss = math.hypot(t.pose[0], t.pose[1])
        if lies == 1:
            first_miss = miss
        t.still(CHECK)
        if miss <= mat:
            return lies, t.time, first_miss
        t.still(WAKE)
        # Off sideways and back: ranges from other directions for the next fit.
        h = t.belief[2] + math.pi / 2
        out = t.belief[:2] + ASIDE * np.array([math.cos(h), math.sin(h)])
        back = t.belief[:2].copy()
        t.go(out)
        t.go(back)
    return 0, math.nan, first_miss


def arm(args):
    mat, sigma, dh, scale, bias, heading, lying, seconds, trials, first = args
    rows = [trial(first + i, mat, sigma, dh, scale, bias, heading, lying, seconds) for i in range(trials)]
    return np.array(rows, dtype=float)


def summary(rows):
    lies, secs, miss = rows[:, 0], rows[:, 1], rows[:, 2]
    charged = secs[lies > 0]
    return {"first": float(np.mean(lies == 1)), "three": float(np.mean((lies >= 1) & (lies <= 3))),
            "ever": float(np.mean(lies > 0)),
            "s50": float(np.median(charged)) if len(charged) else math.nan,
            "s90": float(np.percentile(charged, 90)) if len(charged) else math.nan,
            "miss50": float(np.nanmedian(miss)), "miss90": float(np.nanpercentile(miss, 90))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mat", type=float, nargs="+", default=[0.04, 0.09, 0.20],
                   help="the mat's tolerance e (m): the belly's centre within it charges")
    p.add_argument("--sigma", type=float, nargs="+", default=[0.02, 0.05, 0.10], help="the ranges' noise (m)")
    p.add_argument("--dh", type=float, default=0.15, help="the height between the antennas (m)")
    p.add_argument("--scale", type=float, default=0.05, help="the counted steps' scale error per trial (sigma)")
    p.add_argument("--bias", type=float, default=0.02, help="the ranges' bias per trial (sigma, m)")
    p.add_argument("--heading", type=float, default=2.0, help="the gyro's heading offset per trial (sigma, degrees)")
    p.add_argument("--lying", type=float, default=0.01, help="where the belly lands, off where it stood (sigma, m)")
    p.add_argument("--seconds", type=float, default=600.0, help="at most this long a trial")
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--first", type=int, default=0, help="the first trial's seed")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tsv", help="write the trials (mat, sigma, lies, seconds, miss) here")
    args = p.parse_args()
    arms = list(itertools.product(args.mat, args.sigma))
    chunks = max(1, args.threads)
    jobs = [(m, s, args.dh, args.scale, args.bias, math.radians(args.heading), args.lying, args.seconds,
             len(range(c, args.trials, chunks)), args.first + c * 1_000_000) for m, s in arms for c in range(chunks)]
    with ProcessPoolExecutor(args.threads) as ex:
        out = list(ex.map(arm, jobs))
    print(f"dh {args.dh}, scale {args.scale}, bias {args.bias}, heading {args.heading} deg, lying {args.lying}, "
          f"{args.trials} trials of at most {args.seconds:.0f} s")
    print("mat\tsigma\tfirst lie\twithin 3\tever\ts median\ts 90th\tmiss median\tmiss 90th")
    table = []
    for i, (m, s) in enumerate(arms):
        rows = np.vstack(out[i * chunks:(i + 1) * chunks])
        r = summary(rows)
        print(f"{m:.2f}\t{s:.2f}\t{r['first']:.3f}\t{r['three']:.3f}\t{r['ever']:.3f}\t{r['s50']:.0f}\t{r['s90']:.0f}"
              f"\t{r['miss50']:.3f}\t{r['miss90']:.3f}")
        table += [(m, s, *row) for row in rows]
    if args.tsv:
        np.savetxt(args.tsv, np.array(table), delimiter="\t", fmt="%.4f",
                   header="mat\tsigma\tlies\tseconds\tmiss", comments="")


if __name__ == "__main__":
    main()
