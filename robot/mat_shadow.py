"""Exp418. Can an upright explain the delivered sequence of mat sightings and misses?"""
import math

import numpy as np
from scipy.special import logsumexp

from robot import path_correction, return_causes, return_scan, route_support, target_search
from spider import forage2d

EXPERTS = ("lanepair", "loosepair")
RULES = ("count", "aperture", "late", "every", "distinct", "reverse")


def group_weights(lens, yaw):
    """Assign to the first matching anchor. A chain of small moves can leave a group."""
    close = (np.square(lens[:, None] - lens).sum(axis=-1) <= .05**2)
    close &= np.cos(yaw[:, None] - yaw) >= math.cos(math.radians(7.5))
    anchor = np.full(len(lens), -1)
    for i in range(len(lens)):
        if anchor[i] < 0:
            anchor[close[i] & (anchor < 0)] = i
    return 1. / np.bincount(anchor)[anchor]


def visibility(start, centres, lens, yaw):
    """One fixed possible post per hypothesis. The lens moves, not the post."""
    line = centres - start
    normal = line[:, ::-1] * [-1., 1.] / np.linalg.norm(line, axis=1, keepdims=True)
    along = start + line[:, None] * np.linspace(.25, .75, 5)[:, None]
    posts = along[:, :, None] + normal[:, None, None] * np.linspace(-.1, .1, 9)[:, None]
    ray = centres[:, None] - lens
    distance = np.linalg.norm(ray, axis=-1)
    angle = np.arctan2(ray[..., 1], ray[..., 0]) - yaw
    aperture = ((np.cos(angle) > math.cos(forage2d.FIELD)) & (distance < forage2d.REACH)
                & (distance * np.cos(angle) >= forage2d.MAT_NEAR))
    offset = posts.reshape(len(line), -1, 1, 2) - lens
    ratio = (offset * ray[:, None]).sum(axis=-1) / np.maximum(distance[:, None]**2, 1e-16)
    closest = offset - np.clip(ratio, 0., 1.)[..., None] * ray[:, None]
    clear = np.square(closest).sum(axis=-1) >= .025**2
    return aperture, aperture[:, None] & clear


def contrast(seen, aperture, visible, weights):
    def evidence(mask):
        p = np.where(mask, target_search.DETECT, .05)
        ll = np.log(np.where(seen, p, 1. - p)) @ weights
        return logsumexp(ll) - math.log(ll.size)

    return float(evidence(visible) - evidence(aperture))


def evidence(samples, seen, axis, distance):
    seen = np.asarray(seen, bool)
    if (not len(seen) or samples.shape != (len(seen) * return_scan.RATE + 1, 4)
            or not math.isfinite(axis) or not 0. < distance < np.inf):
        raise ValueError("expected a filtered centre and one poll clock per camera history")
    poses = samples[return_scan.RATE - 1::return_scan.RATE]
    yaw = poses[:, 2]
    lens = poses[:, :2] + forage2d.CAMERA_X * np.column_stack((np.cos(yaw), np.sin(yaw)))
    offsets = return_causes.SHIFTS * [.08, math.tan(math.radians(4.))]
    centres = samples[-1, :2] + distance * (offsets + [1., 0.]) @ path_correction.axes(axis).T
    aperture, visible = visibility(samples[0, :2], centres, lens, yaw)
    weights = group_weights(lens, yaw)
    return dict(frames=len(seen), groups=round(weights.sum()), missing=int((~seen).sum()),
                facing=int(aperture[0].sum()), missed=int((aperture[0] & ~seen).sum()),
                raw=contrast(seen, aperture, visible, np.ones(len(seen))),
                grouped=contrast(seen, aperture, visible, weights))


def scores(row):
    return dict(count=row["missing"] / row["frames"], aperture=row["missed"] / max(1, row["facing"]),
                late=row["frames"], every=row["raw"], distinct=row["grouped"])


def switches(row):
    values = scores(row)
    choose = dict(count=values["count"] > .45, aperture=values["aperture"] > .45, late=values["late"] > 15,
                  every=values["every"] > 1e-12, distinct=values["distinct"] > 1e-12)
    choose["reverse"] = not choose["distinct"]
    return {k: EXPERTS[int(v)] for k, v in choose.items()}


class Scan(route_support.Scan):
    def __init__(self, speeds, move, experts):
        super().__init__(speeds, move, None, "paired")
        self.experts = experts
        self.sightings = []
        self.evidence = None

    def decide(self, o, teacher, previous, proposed):
        self.sightings.append(bool(o["seen"][0]))
        return super().decide(o, teacher, previous, proposed)

    def choose(self, i, points):
        self.evidence = evidence(np.asarray(self.polls), self.sightings, self.axis[i], self.distance[i])
        self.predictor = self.forecast
        return super().choose(i, points)

    def forecast(self, inputs):
        return self.experts[switches(self.evidence)["distinct"]](inputs)
