#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: what the gait does at no command, for the flat world (wiki experiment 64): how far it drifts
treading in place (spider/world2d.py takes DRIFT_SCALE times MuJoCo's drift, a guess), how much treading heats the
servos (the measured heat says as much as walking) and how fast the battery drains treading and lying
(forage2d.DRAIN, LYING_DRAIN, a guess). Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 drift_test.py gaits/omni5.npz [before=5] [tread=10] [after=10] [size=0.16] [room=24.4]

Set the robot facing an AprilTag (tag36h11) 0.5-1 m ahead, the tag upright on something that will not move, its centre
about 10-15 cm above the floor; size is its black square's side (m). The robot lies `before` minutes, reading the
battery every minute (the drain lying); then treads in place, every command 0, `tread` minutes in one-minute parts,
reading the servos' temperatures and the battery after each; then lies `after` minutes reading both every minute. The
camera logs the tags it sees (id, bearing in radians with left positive, distance in m) 4 times a second all along,
into drift_test.json with the battery; each part's walk (with the gyro) goes into tread-<i>.json, the temperatures
into servo_temps.json. Ctrl-C stops it: the robot lies down.
"""
import json
import sys
import threading
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

import servo_temps  # noqa: E402
import tag_camera  # noqa: E402
import walk_brain  # noqa: E402
from heat_test import volts  # noqa: E402

EVERY = 0.25


def main(path, before=5, tread=10, after=10, size=tag_camera.SIZE, room=None, out="drift_test.json"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    camera = tag_camera.TagCamera(size=size)
    log = {"gait": path, "room": room, "size": size, "detector": camera.name, "battery": [], "tags": [], "phases": []}
    running = True

    def watch():
        while running:
            log["tags"].append([round(time.time(), 3), [[i, round(b, 4), round(d, 4)] for i, b, d in camera.tags()]])
            time.sleep(EVERY)

    def save():
        with open(out, "w") as f:
            json.dump(log, f)

    def note(label, temps=True):
        if temps:
            servo_temps.main(label, board=board)
        log["battery"].append([label, time.time(), volts(board)])
        save()
        print(label, log["battery"][-1][2], "V", flush=True)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        walk_brain.lie_down(board)
        log["phases"].append(["before", time.time()])
        note("start")
        for i in range(before):
            time.sleep(60)
            note(f"before-{i + 1}", temps=False)
        log["phases"].append(["tread", time.time()])
        for i in range(tread):
            part = f"tread-{i + 1}.json"
            walk_brain.main(path, 60, hold=i < tread - 1, turns="0", ahead="0", aside="0", out=part, board=board)
            stopped = len(json.load(open(part))["log"]) < 60 * walk_brain.CONTROL_HZ - 1
            if stopped and i < tread - 1:
                walk_brain.lie_down(board)
            note(f"tread-{i + 1}" + (" stopped" if stopped else ""))
            if stopped:
                return
        log["phases"].append(["after", time.time()])
        for i in range(after):
            time.sleep(60)
            note(f"after-{i + 1}")
    except KeyboardInterrupt:
        walk_brain.lie_down(board)
        print("stopped")
    finally:
        running = False
        watcher.join(timeout=1.0)
        camera.close()
        save()


if __name__ == "__main__":
    given = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], int(given.get("before", 5)), int(given.get("tread", 10)), int(given.get("after", 10)),
         float(given.get("size", tag_camera.SIZE)), float(given["room"]) if "room" in given else None)
