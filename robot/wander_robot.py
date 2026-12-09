#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: the two brains together, as in spider/wander.py in MuJoCo. The higher brain, evolved in the
flat world, reads the ultrasonic range once a second and gives the walking brain (omni3) its commands. Stop the Hiwonder
service first: sudo systemctl stop spiderpi.

    python3 wander_robot.py gaits/wander1.npz gaits/omni3.npz 60 [think] [out=wander_robot.json]

With "think" the robot does not move: it lies with its servos released, and every second prints the range and what the
higher brain would command (wave a hand in front of the sensor). Otherwise it stands up, wanders for the seconds and
lies down again (Ctrl-C stops it earlier, keeping the log); the log is walk_brain.py's, with the range and the commands.

A failed read counts as nothing ahead (the flat world's dropout reads the maximum).
"""
import json
import sys
import time

import numpy as np
from smbus2 import SMBus

import sonar_probe
from spider import world2d
from walk_brain import CONTROL_HZ, SERVOS, Board, finish, load_brain, stand_up, walk


def clipped(reading):
    return world2d.SONAR_MAX if reading is None else min(max(reading, 0.02), world2d.SONAR_MAX)


def main(higher_path, walking_path, seconds, think=False, out="wander_robot.json"):
    saved = np.load(higher_path)
    higher = world2d.HigherBrain(saved["params"], int(saved["hidden"]))
    bus = SMBus(1)
    if think:
        start = time.time()
        while time.time() - start < seconds:
            reading = sonar_probe.metres(bus)
            turn, forward, sideways = higher(clipped(reading))
            print(f"range {reading} m: turn {turn:+.2f}, forward {forward:+.2f}, sideways {sideways:+.2f}", flush=True)
            time.sleep(world2d.DECIDE)
        return
    every = round(world2d.DECIDE * CONTROL_HZ)
    state = {"command": np.zeros(3)}

    def commands(k, reading):
        if k % every == 0:
            state["command"] = higher(clipped(reading))
        return state["command"]

    brain = load_brain(walking_path)
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    bias = stand_up(board)
    try:
        log = walk(board, brain, seconds, commands, bias, sonar=lambda: sonar_probe.metres(bus))
    finally:
        finish(board)
    with open(out, "w") as f:
        json.dump({"higher": higher_path, "gait": walking_path, "seconds": seconds,
                   "gyro_bias": np.round(bias, 3).tolist(), "servos": SERVOS, "log": log}, f)


if __name__ == "__main__":
    options = sys.argv[4:]
    given = {o.split("=")[0]: o.split("=")[1] for o in options if "=" in o}
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), "think" in options, given.get("out", "wander_robot.json"))
