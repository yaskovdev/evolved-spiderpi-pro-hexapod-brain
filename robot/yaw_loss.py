"""Exp437 and exp440. Suppress only the final disc message, without telling the client."""
import math

import numpy as np

from robot import four_post_trial, return_body, route_menu, settle_trial, target_search

MODES = ("base", "turn", "strong", "random")
EXTRA = ("pause", "glide")
DELAYED = ("sweep", "clock", "ease")


class Camera:
    def __init__(self, room, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.room, self.mode = room, mode
        self.capture = room.capture
        self.coins = np.random.default_rng([room.seed, 437])
        self.log = []

    def __call__(self, t, frames):
        walls, seen, bearing, distance = self.capture(t, frames)
        end = len(frames) - 1 - int(self.room.camera_delay[t])
        yaw = settle_trial.heading(frames[end]) - settle_trial.heading(frames[end - 5])
        speed = abs(math.remainder(yaw, 360.)) * return_body.HZ / 5
        probability = 0.
        if t and self.mode == "random":
            probability = .5
        elif t and self.mode != "base":
            scale = 28. if self.mode == "turn" else 14.
            probability = 1. - 2. ** (-(speed / scale) ** 2)
        drop = t > 0 and self.coins.random() < probability
        self.log.append((end, speed, probability, drop, seen[0], bearing[0], distance[0]))
        if drop:
            return walls, np.zeros_like(seen), np.zeros_like(bearing), np.zeros_like(distance)
        return walls, seen, bearing, distance


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, arm, speeds):
        if arm not in (*EXTRA, *DELAYED):
            raise ValueError(arm)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = four_post_trial.RULES["taper"]
        self.search_mode = arm
        self.pause = False
        self.origin = self.switch = None

    def slower(self, heading):
        if self.origin is None:
            self.origin = heading
        i = len(self.views) - 1
        if self.switch is None:
            if self.search_mode == "clock":
                ready = i - self.trigger >= 13
            else:
                # The onboard gyro accumulates yaw, including reversals.
                ready = abs(heading - self.origin) >= math.tau
            if ready:
                self.switch = i
        return self.switch is not None

    def decide(self, o, teacher, previous, proposed):
        command, reason = super().decide(o, teacher, previous, proposed)
        if self.trigger is not None and self.start[0] < 0 and proposed[0, 3] <= 0.:
            if self.search_mode in EXTRA or self.slower(o["heading"][0]):
                if self.search_mode in ("glide", "ease"):
                    command[0, 0] *= .5
                elif self.pause:
                    command[0, 0] = 0.
            self.pause = command[0, 0] != 0.
        return command, reason
