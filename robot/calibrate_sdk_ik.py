#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro, with its stock Hiwonder SDK, and moves nothing: the inverse kinematics of the SDK is given a
fake servo board that only records its commands. For 27 positions of each foot around the stand (+-40 mm along x and
y, +-30 mm in height) it saves the servo positions the SDK commands into sdk_ik_calibration.json:
[[leg, foot position (mm, SDK frame), commands], ...]. spider/stock.py fits the joint angles of the model to them.
"""
import itertools
import json
import sys

sys.path.append("/home/pi/spiderpi")
from common import kinematics


class FakeBoard:
    def __init__(self):
        self.log = []

    def bus_servo_set_position(self, duration, positions):
        self.log.append([list(p) for p in positions])

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def main():
    board = FakeBoard()
    ik = kinematics.IK(board)
    calibration = []
    for leg in range(6):
        for dx, dy, dz in itertools.product((-40, 0, 40), (-40, 0, 40), (-30, 0, 30)):
            pose = [list(foot) for foot in ik.initial_pos]
            pose[leg] = [pose[leg][0] + dx, pose[leg][1] + dy, pose[leg][2] + dz]
            board.log.clear()
            ik.stand(pose, t=100)
            calibration.append([leg, pose[leg], board.log[:]])
    with open("sdk_ik_calibration.json", "w") as f:
        json.dump(calibration, f)
    print(f"Saved {len(calibration)} positions to sdk_ik_calibration.json")


if __name__ == "__main__":
    main()
