#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: stands up and walks with an evolved brain for some seconds, the brain running on the robot
25 times a second as in the simulation. Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 walk_brain.py gaits/gait4.npz 4

Needs the spider package (brains.py, model.py, stock.py) next to it. Reading a servo takes about 2 ms, so all 18 would
take the whole control period: each period reads half of them, in turn (the simulation walks the same with that). The
IMU is fed as level and still for now, until its axes are matched to the body's (the gaits so far walk the same
without it). Writes what it read and commanded to walk_brain.json.
"""
import json
import math
import sys
import time

import numpy as np

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board

from spider.brains import BRAINS, INPUTS
from spider.model import JOINT_RANGES, stand_pose
from spider.stock import CALIBRATION

CONTROL_HZ = 25
CLOCK_HZ = 1.5

SERVOS = [s for servos, _, _ in CALIBRATION for s in servos]
K = np.array([k for _, ks, _ in CALIBRATION for k in ks])
B = np.array([b for _, _, bs in CALIBRATION for b in bs])
LOW = np.radians([JOINT_RANGES[p][0] for _ in range(6) for p in ("coxa", "femur", "tibia")])
HIGH = np.radians([JOINT_RANGES[p][1] for _ in range(6) for p in ("coxa", "femur", "tibia")])


def pulses(angles):
    return np.clip(np.round(K * angles + B), 0, 1000).astype(int)


def command(board, angles, seconds):
    board.bus_servo_set_position(seconds, [[s, int(p)] for s, p in zip(SERVOS, pulses(angles))])


def main(path, seconds):
    saved = np.load(path, allow_pickle=True)
    kind = str(saved["brain"]) if "brain" in saved.files else "flat"
    brain = BRAINS[kind](saved["params"], int(saved["hidden"]))
    stand = np.array(stand_pose()).ravel()
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    command(board, stand, 1.0)
    time.sleep(1.5)
    angles = stand.copy()
    log = []
    period = 1 / CONTROL_HZ
    start = time.time()
    for k in range(int(seconds * CONTROL_HZ)):
        t = k * period
        for i in range(k % 2, 18, 2):
            p = board.bus_servo_read_position(SERVOS[i])
            if p:
                angles[i] = (p[0] - B[i]) / K[i]
        x = np.empty(INPUTS)
        x[0], x[1] = math.sin(2 * math.pi * CLOCK_HZ * t), math.cos(2 * math.pi * CLOCK_HZ * t)
        x[2:20] = angles - stand
        x[20:23] = (0.0, 0.0, -1.0)
        x[23:26] = 0.0
        target = np.clip(stand + brain(x), LOW, HIGH)
        command(board, target, period)
        log.append([round(time.time() - start, 4), pulses(angles).tolist(), pulses(target).tolist()])
        delay = start + (k + 1) * period - time.time()
        if delay > 0:
            time.sleep(delay)
    walked = time.time() - start
    command(board, stand, 0.5)
    time.sleep(0.6)
    print("walked", round(walked, 2), "s,", len(log), "periods")
    with open("walk_brain.json", "w") as f:
        json.dump({"gait": path, "seconds": seconds, "servos": SERVOS, "log": log}, f)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 4.0)
