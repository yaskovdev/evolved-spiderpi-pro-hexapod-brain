"""Exp314. The measured floor in the axes of the phone, translated to each starting body centre."""
import math

import numpy as np

from robot import echo_room, paired_replay, paired_report, return_body
from spider import sonar_route

PILOT = np.array([(180, 875), (1210, 580)])


def first_view(folder):
    _, log = paired_report.decisions(folder)
    row = log[0]
    rays = paired_report.events(folder / "ranges.jsonl")[0]
    if (row["frame"] != rays["frame"] or not np.array_equal(np.round(rays["walls"], 3), row["walls"])
            or row["lie"] or any(row["pos"]) or not row["frame_fresh"] or not row["sonar_fresh"]):
        raise ValueError(f"missing common first observation on {folder.name}")
    return paired_replay.observation({**row, **rays})


def outline(box):
    """Inscribed 5 cm discs for the frozen sector camera only. The beam and contacts use the exact box."""
    half = box.half - echo_room.LEG
    corners = box.centre + (half * [[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ box.axes.T
    return np.vstack([np.linspace(a, b, math.ceil(np.linalg.norm(b - a) / echo_room.LEG), endpoint=False)
                      for a, b in zip(corners, np.roll(corners, -1, axis=0))])


class Apartment(return_body.Room):
    def __init__(self, start, disc, scale, seed, layout, condition):
        if layout not in ("pilot", "patch") or condition not in ("ordinary", "burst", "blind"):
            raise ValueError((layout, condition))
        offset = disc - np.array([float(start["dx"]), float(start["dy"])])
        self.furniture = f = echo_room.Furniture(scale, offset)
        self.bounds = f.patch.copy()
        if layout == "pilot":
            lo, hi = PILOT * [scale, -scale] - offset
            self.bounds[0] = np.maximum(lo, f.patch[0])
            self.bounds[1] = np.minimum(hi, f.patch[1])
        self.prepare(start, seed, layout, condition)

    def prepare(self, start, seed, layout, condition):
        self.layout, self.seed, self.condition = layout, seed, condition
        self.fixed, self.offset, self.burst = False, None, None
        self.initial = np.radians([float(start["heading"])])
        self.initial_disc = np.array([float(start["dx"]), float(start["dy"])])
        self.disc = self.initial_disc[None].copy()
        f = self.furniture
        if self.outside(np.zeros(2)):
            raise ValueError("start outside the measured patch")
        self.half = np.array([5.])  # No square wall within visual range of the survey.
        self.centres = np.vstack([f.legs, *map(outline, f.boxes), self.disc])[None]
        self.radii = np.full(self.centres.shape[:2], echo_room.LEG)
        self.radii[0, -1] = 0.
        self.setup([seed], layout, "persistent")
        if condition == "blind":
            self.hidden[:] = True

    def furnish(self, world):
        self.furniture.add(world, prefix="arena_", group=2, **return_body.FURNITURE)

    def outside(self, xy):
        lo, hi = self.bounds
        return not (lo[0] < xy[0] < hi[0] and lo[1] < xy[1] < hi[1])

    def sound(self, body, tick):
        raw = body.echo()
        if self.condition == "blind":
            return 2.
        if self.condition == "burst":
            d = body.d
            delta = self.initial_disc + d.qpos[25:27] - d.site_xpos[body.sonar, :2]
            axis = d.site_xmat[body.sonar].reshape(3, 3)[:2, 2]
            if self.burst is None and np.linalg.norm(delta) <= .55:
                angle = math.atan2(axis[0] * delta[1] - axis[1] * delta[0], axis @ delta)
                if abs(angle) <= sonar_route.BEARINGS[-1]:
                    self.burst = tick
            if self.burst is not None and tick < self.burst + 4 * return_body.HZ:
                return min(raw, .43)
        return raw


class ShortClaw(Apartment):
    """Exp391. Shorten only the massless collision capsule, keeping its base and axis."""

    def spec(self):
        spec = super().spec()
        ends = spec.geom("claw").fromto
        direction = ends[3:] - ends[:3]
        ends[3:] -= .02 / direction[0] * direction
        return spec
