#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: the claw camera's frames against the sonar, for the camera as a range finder. The robot
stands with the arm at rest (709/91/327), then STEPS times: waits, saves the latest frame (OUT_NN.jpg) and the sonar's
median range (OUT.json), and walks SECONDS with the command (turn, ahead); it stops early when the sonar reads below
STOP_AT. Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 range_scan.py STEPS TURN SECONDS [exposure=auto] [AHEAD=0] [STOP_AT=0] [OUT=/tmp/scan]

Turning in place (TURN 0.6, AHEAD 0) scans the room; TURN 0 with AHEAD -0.6 steps back from a flat target.
"""
import json, sys, threading, time
import cv2
import camera_probe, walk_brain

def main(turns=12, turn="0.6", seconds=1.0, exposure="auto", ahead="0", stop_at=0.0, out="/tmp/scan", gait="gaits/omni5.npz"):
    board, bus = camera_probe.board_and_sonar()
    camera_probe.arm(board, 709, 91, 327)
    latest = {}
    stop = threading.Event()
    def grab():
        cam = camera_probe.open_camera(exposure)
        while not stop.is_set():
            ok, f = cam.read()
            if ok:
                latest["f"], latest["t"] = f, time.time()
        cam.release()
    th = threading.Thread(target=grab, daemon=True); th.start()
    meta = []
    try:
        for i in range(turns):
            time.sleep(1.5)
            settled = time.time()
            while latest.get("t", 0) < settled + 0.3:
                time.sleep(0.05)
            cv2.imwrite(f"{out}_{i:02d}.jpg", latest["f"])
            meta.append({"i": i, "sonar": camera_probe.sonar_median(bus, 9)})
            print(meta[-1], flush=True)
            if meta[-1]["sonar"] is not None and meta[-1]["sonar"] < stop_at:
                break
            walk_brain.main(gait, seconds, hold=True, turns=turn, ahead=ahead, aside="0", out=f"{out}_turn{i:02d}.json", board=board)
    finally:
        stop.set(); th.join(2)
        walk_brain.lie_down(board)
        json.dump(meta, open(out + ".json", "w"))

if __name__ == "__main__":
    main(*[type_(a) for type_, a in zip((int, str, float, str, str, float), sys.argv[1:])])
