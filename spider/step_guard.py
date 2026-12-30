"""Check one proposed walk in the body frame, independently of the map (exp280, 285, 287 and 291)."""
import math
from collections import deque

import numpy as np
from numba import njit

from spider import forage2d, world2d

KEEP = 2.1
LONG_KEEP = 6.1
RADIUS = world2d.RADIUS + 0.025
LAG = world2d.REAL_LAG
TURN, FORWARD, SIDE = np.array(world2d.REAL_GAINS) * (world2d.TURN, world2d.FORWARD, world2d.SIDE)
BACK = world2d.REAL_GAINS[1] * world2d.BACK
# Distance from the panned lens to the edge of the leg disc along each sector centre.
LEG_EDGE = (np.sqrt(world2d.RADIUS**2 - (forage2d.CAMERA_X * np.sin(forage2d.WALL_ANGLES))**2)
            - forage2d.CAMERA_X * np.cos(forage2d.WALL_ANGLES))


@njit(cache=True)
def clearance(points, previous, turn, forward, side, quarters=4):
    """Sweep one lag, then hold this command for quarters of a decision. Include the braking reserve."""
    x = y = yaw = 0.
    end = np.inf
    for j in range(quarters + 1):
        if j == 0:
            t, f, s = previous[0], previous[1], previous[2]
            dt = LAG
        else:
            t, f, s = turn, forward, side
            dt = world2d.DECIDE / 4
        angle = dt * (t * TURN + abs(t) * world2d.REAL_TURN_SKEW + max(f, 0.) * world2d.REAL_CURVE)
        c, si = math.cos(yaw + angle / 2), math.sin(yaw + angle / 2)
        yaw += angle
        vx, vy = (FORWARD if f >= 0 else BACK) * f, SIDE * s
        dx, dy = dt * (c * vx - si * vy), dt * (si * vx + c * vy)
        length2 = dx * dx + dy * dy
        for k in range(len(points)):
            radius = points[k, 2]
            if radius <= 0.:
                continue
            u, v = points[k, 0] - x, points[k, 1] - y
            frac = max(0., min(1., (u * dx + v * dy) / max(1e-12, length2)))
            gap2 = (u - frac * dx)**2 + (v - frac * dy)**2
            # The old command's remaining travel cannot be undone. Never move further into the obstacle.
            if j and gap2 < min(radius * radius, u * u + v * v) - 1e-10:
                return -np.inf
            if j == quarters:
                end = min(end, math.hypot(u - dx, v - dy) - radius)
        x, y = x + dx, y + dy
    return end


@njit(cache=True)
def protect(command, previous, points, stop):
    """Keep a clear command. Otherwise try slower or lateral steps, never add forward or reverse."""
    turn, f, s = command[0], command[1], command[2]
    if f == 0. and s == 0.:
        return
    if stop and f > 0.:
        f = 0.
        command[1] = 0.
    if clearance(points, previous, turn, f, s) > -np.inf:
        return
    for scale in (1., 0.65, 0.35, 0.):
        best, lateral = -np.inf, 0.
        for side in (s, 0., -1., 1.):
            gap = clearance(points, previous, turn, f * scale, side)
            value = min(gap, 0.10) - 0.005 * abs(side - s)
            if value > best:
                best, lateral = value, side
        if best > -np.inf:
            command[1], command[2] = f * scale, lateral
            return
    command[1] = command[2] = 0.


@njit(cache=True)
def apply(command, previous, points, stop):
    for i in range(len(command)):
        protect(command[i], previous[i], points[i], stop[i])


def narrow_groups(near):
    """Any sector in a run of at least three belongs to some adjacent triple."""
    triple = near[:, :-2] & near[:, 1:-1] & near[:, 2:]
    narrow = near.copy()
    for offset in range(3):
        narrow[:, offset:offset + triple.shape[1]] &= ~triple
    return narrow


class StepGuard:
    def __init__(self, mode):
        if mode not in ("echo", "full", "long", "span", "narrow", "outside"):
            raise ValueError("SPIDER_STEP_GUARD needs echo, full, long, span, narrow or outside")
        self.full = mode != "echo"
        self.keep = KEEP if mode in ("echo", "full") else LONG_KEEP
        self.span = mode == "span"
        self.selective = mode in ("narrow", "outside")
        self.outside = mode == "outside"
        self.history = deque()
        self.pause_start = None

    def extend_narrow(self, seconds, pause_start=None):
        """Extend all narrow groups or only those still known at a single planned pause per robot."""
        if not self.selective:
            raise ValueError("only narrow groups can bridge a pause")
        self.keep = LONG_KEEP + seconds
        self.pause_start = pause_start

    def observe(self, now, pos, heading, echo, walls, previous, *, pan=0., age=0., stalled=False, awake=True):
        """Range endpoints in short odometry. Only span keeps evidence from a clipped sector."""
        n = len(pos)
        echo = np.asarray(echo, float)
        awake = np.broadcast_to(awake, n)
        missing = ~np.isfinite(echo) | (echo >= world2d.SONAR_MAX)
        points = np.zeros((n, 3 + forage2d.WALL_RAYS, 3))
        rays = world2d.SONAR_RAYS
        points[:, :3, 0] = world2d.SONAR_X + echo[:, None] * np.cos(rays)
        points[:, :3, 1] = echo[:, None] * np.sin(rays)
        points[:, :3, 2] = np.where(awake & (echo > 0.) & (echo < 0.8), RADIUS, 0.)[:, None]
        if not self.full:
            return points[:, :3], np.zeros(n, bool)

        pan = np.broadcast_to(pan, n)
        age = np.broadcast_to(age, n)
        fresh = (age >= 0.) & (age < 0.5) & awake
        walls = np.full((n, forage2d.WALL_RAYS), np.nan) if walls is None else np.asarray(walls, float)
        angles = pan[:, None] + forage2d.WALL_ANGLES
        # Logs round to a millimetre. A clipped depth is only an upper bound.
        bounded = walls <= forage2d.WALL_NEAR + 0.0005
        front = np.abs(angles) <= forage2d.WALL_CLAWS
        blind = ~fresh | np.all(~front | bounded | ~np.isfinite(walls), axis=1)
        stop = (missing & blind) | np.broadcast_to(stalled, n)
        while self.history and now - self.history[0][0] > self.keep:
            self.history.popleft()
        if self.history:
            last, origin, _, _ = self.history[-1]
            if 0.8 <= now - last <= 1.2:
                stop |= (previous[:, 1] > 0.5) & (np.linalg.norm(pos - origin, axis=1) < 0.025)

        # An unresolved sector threatens this step at its bearing. Its range is not known.
        d = np.where(bounded, world2d.RADIUS, walls)
        points[:, 3:, 0] = forage2d.CAMERA_X * np.cos(pan[:, None]) + d * np.cos(angles)
        points[:, 3:, 1] = forage2d.CAMERA_X * np.sin(pan[:, None]) + d * np.sin(angles)
        near = fresh[:, None] & (walls < 0.9)
        points[:, 3:, 2] = np.where(near, RADIUS + FORWARD * age[:, None], 0.)
        if self.outside:
            frame = fresh & np.isfinite(walls).all(axis=1)
            cp, sp = np.cos(pan[:, None]), np.sin(pan[:, None])
        c, s = np.cos(heading), np.sin(heading)
        basis = np.array([[c, s], [-s, c]]).transpose(2, 0, 1)
        clouds = [points]
        for when, _, old, narrow in self.history:
            old[~awake, :, 2] = 0.
            relative = old.copy()
            relative[:, :, :2] = (old[:, :, :2] - pos[:, None]) @ basis.swapaxes(1, 2)
            if self.selective and now - when > KEEP:
                relative[:, :3, 2] = 0.
                relative[:, 3:, 2] *= narrow
                if self.pause_start is not None and now - when > LONG_KEEP:
                    # The batch shares a buffer, not a pause. Do not bring back already expired points.
                    age_at_pause = self.pause_start - when
                    bridge = (self.pause_start <= now) & (age_at_pause >= 0.) & (age_at_pause <= LONG_KEEP)
                    relative[~bridge, 3:, 2] = 0.
                if self.outside:
                    # Mask this step only. The same point may leave the panned view again.
                    x, y = relative[:, 3:, 0], relative[:, 3:, 1]
                    ahead = cp * x + sp * y - forage2d.CAMERA_X
                    visible = np.abs(cp * y - sp * x) <= ahead * math.tan(forage2d.FIELD)
                    relative[:, 3:, 2][visible & frame[:, None]] = 0.
            clouds.append(relative)
        saved = points.copy()
        saved[:, 3:, 2][bounded] = 0.
        if self.span and bounded.any():
            # The current step is unchanged. Only subsequent steps see the three possible depths.
            depths = np.linspace(LEG_EDGE, walls, 3, axis=-1)
            interval = np.zeros((*depths.shape, 3))
            interval[..., 0] = forage2d.CAMERA_X * np.cos(pan[:, None, None]) + depths * np.cos(angles[..., None])
            interval[..., 1] = forage2d.CAMERA_X * np.sin(pan[:, None, None]) + depths * np.sin(angles[..., None])
            interval[..., 2] = np.where(bounded, points[:, 3:, 2], 0.)[..., None]
            saved = np.concatenate((saved, interval.reshape(n, -1, 3)), axis=1)
        saved[:, :, :2] = pos[:, None] + saved[:, :, :2] @ basis
        self.history.append((now, pos.copy(), saved, narrow_groups(near) if self.selective else None))
        return np.concatenate(clouds, axis=1), stop
