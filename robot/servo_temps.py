#!/usr/bin/env python3
"""
Reads the temperature of all 23 bus servos (the legs' and the arm's) (°C, by the servos' own sensors) and appends it, with the time and a label,
to servo_temps.json: before and after walks it shows how fast walking heats the servos and resting cools them, for
the "fatigue" drive (wiki, Goals and plan). Prints the hottest servos.

    python3 servo_temps.py LABEL [out=servo_temps.json]
"""
import json
import os
import sys
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

from spider.stock import CALIBRATION  # noqa: E402

# The legs' 18 and the arm's 5 (21-25: base, shoulder, elbow, wrist, claw).
SERVOS = [s for servos, _, _ in CALIBRATION for s in servos] + [21, 22, 23, 24, 25]


def read(board, servo, tries=5):
    for _ in range(tries):
        value = board.bus_servo_read_temp(servo)
        if value:
            return int(value[0])
        time.sleep(0.01)
    return None


def main(label, out="servo_temps.json", board=None):
    if board is None:
        board = Board()
        board.enable_reception()
        time.sleep(0.5)
    temps = {servo: read(board, servo) for servo in SERVOS}
    known = {s: t for s, t in temps.items() if t is not None}
    if known:
        hottest = sorted(known, key=known.get, reverse=True)[:4]
        print(f"servo temperatures: {min(known.values())}-{max(known.values())} °C, mean "
              f"{sum(known.values()) / len(known):.1f}; hottest " + ", ".join(f"{s}: {known[s]}" for s in hottest)
              + (f"; no reading from {len(temps) - len(known)}" if len(known) < len(temps) else ""))
    else:
        print("servo temperatures: no reading")
    readings = json.load(open(out)) if os.path.exists(out) else []
    readings.append({"label": label, "time": time.time(), "temps": temps})
    with open(out, "w") as f:
        json.dump(readings, f)


if __name__ == "__main__":
    given = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], given.get("out", "servo_temps.json"))
