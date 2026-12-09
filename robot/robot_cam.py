#!/usr/bin/env python3
"""
Records what the robot sees: its camera (on the claw, 640 x 480) into an MJPEG .avi for SECONDS, with every frame's
time (Unix seconds) in OUT.json, to put next to the overhead camera's film of the same walk. Run it in the background
alongside a walk:

    python3 robot_cam.py SECONDS [out=robot_cam.avi] [fps=30]
"""
import json
import sys
import time

import cv2


def main(seconds, out="robot_cam.avi", fps=30):
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FPS, float(fps))
    width, height = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)), int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (width, height))
    times = []
    end = time.time() + float(seconds)
    try:
        while time.time() < end:
            ok, frame = camera.read()
            if not ok:
                continue
            times.append(time.time())
            writer.write(frame)
    finally:
        writer.release()
        camera.release()
        with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
            json.dump({"size": [width, height], "times": times}, f)
        if len(times) > 1:
            print(f"robot camera: {len(times)} frames, {(len(times) - 1) / (times[-1] - times[0]):.1f} fps", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], **dict(a.split("=", 1) for a in sys.argv[2:]))
