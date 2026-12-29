"""A short-lived target in odometry, independent of landmark association (exp273)."""
from collections import deque

import numpy as np

from spider import forage2d, mat_slam

WINDOW = 12.
JUMP = 0.45


class LocalMat:
    def __init__(self, n):
        self.history = deque()
        self.point = np.zeros((n, 2))
        self.face = np.zeros(n)
        self.valid = np.zeros(n, bool)
        self.refused = np.zeros(n, bool)
        self.looks = np.zeros(n, int)
        self.unmatched = np.zeros(n, int)

    def update(self, o, refused):
        """Only raw odometry and fresh anonymous measurements. A refusal labels, never changes, the vector."""
        now = float(o["time"])
        pos, heading = np.asarray(o["pos"]), np.asarray(o["heading"])
        awake = (np.asarray(o.get("asleep", 0)) == 0) & np.asarray(o.get("alive", True), bool)
        seen = awake & np.asarray(o["seen"], bool) & np.asarray(o.get("frame_fresh", True), bool)
        while self.history and now - self.history[0][0] > WINDOW:
            self.history.popleft()
        points = np.zeros_like(self.point)
        total = np.zeros_like(self.face)
        for _, p, weight in self.history:
            weight *= awake
            points += weight[:, None] * p
            total += weight
        if seen.any():
            distance = np.where(seen, o["distance"], 0.)
            bearing = np.where(seen, o["bearing"], 0.)
            cam = heading + np.asarray(o.get("pan", 0.))
            vector, _ = mat_slam.reading(forage2d.CAMERA_X, heading, cam, bearing, distance)
            point = pos + vector
            restart = seen & (total > 0) & (np.linalg.norm(points - total[:, None] * point, axis=1) > JUMP * total)
            if restart.any():
                for _, _, weight in self.history:
                    weight[restart] = 0.
                total[restart], points[restart] = 0., 0.
            weight = seen / np.maximum(forage2d.MAT_NEAR, distance) ** 2
            self.history.append((now, point, weight))
            points += weight[:, None] * point
            total += weight
            self.face[seen] = (heading + bearing)[seen]
            self.refused[seen] = np.broadcast_to(refused, seen.shape)[seen]
            self.looks += seen
            self.unmatched += seen & self.refused
        self.valid = total > 0
        self.point[self.valid] = points[self.valid] / total[self.valid, None]
        self.refused &= self.valid
        return np.where(self.valid[:, None], self.point - pos, np.nan)

    def target(self, raw, mapped, mode):
        """Express the same body-relative target in the current map frame, never writing to the map."""
        delta = self.update(raw, np.asarray(mapped["which"]) < 0)
        turn = np.asarray(mapped["heading"]) - np.asarray(raw["heading"])
        point = mapped["pos"] + forage2d.turned(delta, turn)
        if mode == "refused":
            point[~self.refused] = np.nan
        return np.column_stack((point, self.face + turn, self.refused))
