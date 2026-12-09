#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: how fast walking heats the servos and rest cools them, for the fatigue drive
(spider/forage2d.py --heat, whose heating is guessed so far). The robot walks with a brain (omni5) in one-minute parts,
turning in place, left and right in turn, so that it stays where it is; after each part it keeps standing and reads all
18 servos' temperatures and the battery. Then it lies down with its servos released and reads them every minute while
they cool. Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 heat_test.py gaits/omni5.npz [walk=10] [rest=5] [room=26.6]

walk and rest are minutes; room is the room's temperature (°C), written down with the readings. Each part's walk goes
into heat-walk-<i>.json, the temperatures into servo_temps.json (labels start, walk-<minutes>, rest-<minutes>), the
battery into heat_test.json. Ctrl-C stops it: the robot lies down.
"""
import json
import sys
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

import servo_temps  # noqa: E402
import walk_brain  # noqa: E402


def volts(board, tries=5):
    for _ in range(tries):
        value = board.get_battery()
        if value:
            return value / 1000
        time.sleep(0.05)
    return None


def main(path, walk=10, rest=5, room=None, out="heat_test.json"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    log = {"gait": path, "room": room, "battery": []}

    def note(label):
        servo_temps.main(label, board=board)
        log["battery"].append([label, time.time(), volts(board)])
        with open(out, "w") as f:
            json.dump(log, f)

    note("start")
    for i in range(walk):
        part = f"heat-walk-{i + 1}.json"
        walk_brain.main(path, 60, hold=i < walk - 1, turns="1" if i % 2 == 0 else "-1", ahead="0", out=part,
                       board=board)
        # The walk takes a Ctrl-C as the end of the walk; then the whole test stops.
        stopped = len(json.load(open(part))["log"]) < 60 * walk_brain.CONTROL_HZ - 1
        if stopped and i < walk - 1:
            walk_brain.lie_down(board)
        note(f"walk-{i + 1}" + (" stopped" if stopped else ""))
        if stopped:
            return
    for i in range(rest):
        time.sleep(60)
        note(f"rest-{i + 1}")


if __name__ == "__main__":
    given = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], int(given.get("walk", 10)), int(given.get("rest", 5)),
         float(given["room"]) if "room" in given else None)
