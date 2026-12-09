#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: how fast just standing heats the servos. It stands up, holds the stand for some minutes,
reading the servos' temperatures and the battery every 30 s, then lies down. Standing turned out to heat them faster
than walking: servo 5 went 52 -> 82 °C in 3 minutes (robot session of 2026-12-09), next to its limit of 85.
Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 stand_heat.py [minutes=3]

The temperatures go into servo_temps.json (labels stand-<seconds>), the battery into stand_heat.json.
"""
import json
import sys
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

import servo_temps  # noqa: E402
import walk_brain  # noqa: E402
from heat_test import volts  # noqa: E402


def main(minutes=3, out="stand_heat.json"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    log = []

    def read(label):
        servo_temps.main(label, board=board)
        log.append([label, time.time(), volts(board)])

    read("stand-0")
    walk_brain.stand_up(board)
    try:
        for k in range(1, int(minutes * 2) + 1):
            time.sleep(30)
            read(f"stand-{30 * k}")
    finally:
        walk_brain.finish(board)
        with open(out, "w") as f:
            json.dump(log, f)


if __name__ == "__main__":
    main(**{k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])})
