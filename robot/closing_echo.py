"""Exp376. Compare closing rates without treating a fresh reflector as motion of the last one."""
import math

import cv2
import numpy as np

from robot import sonar_approach
from spider import world2d

NEAR = .25
VAR = world2d.SONAR_NOISE**2
POWER = .1


class Filter:
    def __init__(self, gated):
        self.gated = gated
        self.kf = cv2.KalmanFilter(2, 1, 0, cv2.CV_64F)
        self.kf.measurementMatrix = np.array([[1., 0.]])
        self.kf.measurementNoiseCov = np.array([[VAR]])

    def update(self, dt, echo):
        kf = self.kf
        innovation = None
        if dt is not None:
            kf.transitionMatrix = np.array([[1., dt], [0., 1.]])
            kf.processNoiseCov = POWER * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
            predicted = kf.predict()[0, 0]
            innovation = float((echo - predicted) / math.sqrt(kf.errorCovPre[0, 0] + VAR))
            if not self.gated or abs(innovation) <= 3.:
                estimate = kf.correct(np.array([[echo]]))
                return float(estimate[1, 0]), innovation
        kf.statePost = np.array([[echo], [0.]])
        kf.errorCovPost = np.diag([VAR, sonar_approach.SPEEDS[0]**2])
        return 0., innovation


def horizon(echo, rate):
    if echo < NEAR:
        return -math.inf
    return (echo - NEAR) / -rate if rate < 0. else math.inf


class Monitor:
    def __init__(self):
        self.track, self.keep = Filter(True), Filter(False)
        self.last = None

    def read(self, now, echo, forward):
        valid = 0. < echo < world2d.SONAR_MAX
        track = keep = delta = z = None
        pair = math.inf
        if valid:
            dt = None
            if self.last is not None:
                t, old = self.last
                dt = now - t
                if dt <= 0.:
                    raise ValueError("unordered readings")
                delta = (echo - old) / dt
                pair = max(echo, old)
            track, z = self.track.update(dt, echo)
            keep, _ = self.keep.update(dt, echo)
        self.last = (now, echo) if valid else None

        # A smaller score warns sooner. Preserve the local stop even at the first reading of a new track.
        moving = valid and forward > 0.
        scores = dict(range_m=echo if moving else math.inf,
                      twice_m=(-math.inf if echo < NEAR else pair) if moving else math.inf)
        for name, rate in (("track", track), ("keep", keep), ("difference", delta)):
            scores[name + "_s"] = horizon(echo, rate or 0.) if moving else math.inf
        return dict(track_rate=track, keep_rate=keep, difference_rate=delta, innovation=z,
                    restart=int(z is not None and abs(z) > 3.), **scores)
