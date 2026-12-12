#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: the forager (spider/forage2d.py) with the walking brain, as spider/forage.py in MuJoCo. Every
second the forager gets the ultrasonic range, a virtual battery and what the camera sees (robot/tag_camera.py: the
nearest AprilTag within the forager's field of view and reach) and gives omni3 its commands. The battery and the food
follow the flat world's rules: it drains, faster when walking; standing within EAT_RANGE of a tag, seeing it, for EAT
seconds refills it, and that tag is ignored for the regrow seconds. When the battery runs out the robot stands still.
Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 forage_robot.py gaits/forage2.npz gaits/omni3.npz 120 [think] [fov=73] [size=0.16] [regrow=60]
        [battery=0.8] [out=forage_robot.json]

With "think" the robot does not move: every second it prints what it senses and what the forager would command (hold a
tag in front of the camera). The log is walk_brain.py's, with the forager's decisions.
"""
import json
import math
import sys
import time

import numpy as np
from smbus2 import SMBus

import sonar_probe
import tag_camera
from spider import forage2d, world2d
from walk_brain import CONTROL_HZ, SERVOS, Board, finish, load_brain, stand_up, walk


def clipped(reading):
    return world2d.SONAR_MAX if reading is None else min(max(reading, 0.02), world2d.SONAR_MAX)


class Forager:
    """The forager with its battery and food, one decision at a time."""

    def __init__(self, path, battery, regrow):
        saved = np.load(path)
        self.brain = forage2d.ForagerBrain(saved["params"], int(saved["hidden"]))
        self.battery, self.regrow = battery, regrow
        self.gone, self.eating, self.meals, self.lived = {}, 0.0, 0, 0.0
        self.command = np.zeros(3)
        self.decisions = []

    @property
    def alive(self):
        return self.battery > 0

    def decide(self, t, reading, tags):
        dt = world2d.DECIDE
        self.battery -= dt / forage2d.LIFE * (1 + forage2d.EFFORT * np.abs(self.command).max())
        self.gone = {i: left - dt for i, left in self.gone.items() if left - dt > 0}
        if not self.alive:
            self.command = np.zeros(3)
            return self.command
        self.lived += dt
        visible = [tag for tag in tags if tag[0] not in self.gone and abs(tag[1]) < forage2d.FIELD
                   and tag[2] < forage2d.REACH]
        seen = min(visible, key=lambda tag: tag[2]) if visible else None
        self.eating = self.eating + dt if seen is not None and seen[2] < forage2d.EAT_RANGE else 0.0
        ate = self.eating >= forage2d.EAT
        if ate:
            self.battery, self.eating = 1.0, 0.0
            self.gone[seen[0]] = self.regrow
            self.meals += 1
        self.command = self.brain(clipped(reading), self.battery, seen is not None,
                                  *(seen[1:] if seen is not None else (0.0, 0.0)))
        self.decisions.append([round(t, 2), None if reading is None else round(reading, 3), round(self.battery, 3),
                               None if seen is None else [int(seen[0]), round(seen[1], 3), round(seen[2], 3)],
                               bool(ate), np.round(self.command, 3).tolist()])
        return self.command

    def describe(self, t):
        _, reading, battery, seen, ate, (turn, forward, sideways) = self.decisions[-1] if self.decisions else (
            t, None, self.battery, None, False, (0, 0, 0))
        tag = "no tag" if seen is None else f"tag {seen[0]} {math.degrees(seen[1]):+.0f}° {seen[2]:.2f} m"
        return (f"{t:5.1f} s range {reading} m, {tag}, battery {battery:.2f}{' ATE' if ate else ''}: "
                f"turn {turn:+.2f}, forward {forward:+.2f}, sideways {sideways:+.2f}")


def main(forager_path, walking_path, seconds, think=False, fov=tag_camera.FOV, size=tag_camera.SIZE,
         regrow=forage2d.REGROW, battery=0.8, out="forage_robot.json"):
    forager = Forager(forager_path, battery, regrow)
    bus = SMBus(1)
    camera = tag_camera.TagCamera(fov=fov, size=size)
    print(f"detector: {camera.name}", flush=True)
    start = time.time()
    try:
        if think:
            while time.time() - start < seconds:
                t = time.time() - start
                forager.decide(t, sonar_probe.metres(bus), camera.tags())
                print(forager.describe(t), flush=True)
                time.sleep(world2d.DECIDE)
            return
        every = round(world2d.DECIDE * CONTROL_HZ)

        def commands(k, reading):
            if k % every == 0:
                forager.decide(k / CONTROL_HZ, reading, camera.tags())
                print(forager.describe(k / CONTROL_HZ), flush=True)
            return forager.command

        brain = load_brain(walking_path)
        board = Board()
        board.enable_reception()
        time.sleep(0.5)
        bias = stand_up(board)
        try:
            log = walk(board, brain, seconds, commands, bias, sonar=lambda: sonar_probe.metres(bus))
        finally:
            finish(board)
        print(f"lived {forager.lived:.0f} s, {forager.meals} meals, battery {max(forager.battery, 0):.2f}")
        with open(out, "w") as f:
            json.dump({"forager": forager_path, "gait": walking_path, "seconds": seconds, "fov": fov, "size": size,
                       "regrow": regrow, "battery": battery, "detector": camera.name,
                       "gyro_bias": np.round(bias, 3).tolist(), "servos": SERVOS, "lived": forager.lived,
                       "meals": forager.meals, "decisions": forager.decisions, "log": log}, f)
    finally:
        camera.close()


if __name__ == "__main__":
    options = sys.argv[4:]
    given = {o.split("=")[0]: o.split("=")[1] for o in options if "=" in o}
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), "think" in options,
         float(given.get("fov", tag_camera.FOV)), float(given.get("size", tag_camera.SIZE)),
         float(given.get("regrow", forage2d.REGROW)), float(given.get("battery", 0.8)),
         given.get("out", "forage_robot.json"))
