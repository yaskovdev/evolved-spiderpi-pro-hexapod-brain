"""
Runs on the Mac: drives the real robot (robot/body_server.py) through a fixed plan of commands, to measure how the gait
really moves (speeds, lag, drift) against the flat world's model (world2d: FORWARD, BACK, SIDE, TURN, LAG), with the
phone's camera filming the floor (robot/captures/live-20261212/floor-calibration-wide.json maps its pixels to the floor).

    python robot/command_plan.py --robot 192.168.1.161 [--out plan.jsonl] [--video plan.mp4] [--rest 3]

Each segment's command [turn, forward, side] is held for its seconds, then the robot steps on the spot for --rest s.
Every reply (about 10 a second) goes as a JSON line into --out with the Mac's time and the segment. --video records the
phone (avfoundation device 0) from before the robot stands up until it lies down again; the stand-up, seen in the
video and logged, puts the two clocks together.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_brain import Body  # noqa: E402

PLAN = [  # (name, [turn, forward, side], seconds)
    ("still", [0, 0, 0], 5),
    ("forward", [0, 1, 0], 5), ("back", [0, -1, 0], 5),
    ("forward half", [0, 0.5, 0], 6), ("back half", [0, -0.5, 0], 6),
    ("left", [0, 0, 1], 6), ("right", [0, 0, -1], 6),
    ("turn left", [1, 0, 0], 6), ("turn right", [-1, 0, 0], 6),
    ("turn left half", [0.5, 0, 0], 6), ("turn right half", [-0.5, 0, 0], 6),
    ("arc left", [0.5, 1, 0], 6), ("arc back", [-0.5, -1, 0], 6),
    ("diagonal", [0, 1, 1], 5), ("diagonal back", [0, -1, -1], 5),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True)
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--out", default="plan.jsonl")
    parser.add_argument("--video")
    parser.add_argument("--rest", type=float, default=3.0)
    parser.add_argument("--rate", type=float, default=10.0)
    args = parser.parse_args()
    recorder = None
    if args.video:
        recorder = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "avfoundation", "-framerate", "30", "-video_size", "1920x1080",
             "-pixel_format", "nv12", "-i", "0:none", "-fps_mode", "vfr", "-c:v", "h264_videotoolbox", "-b:v", "8M", args.video],
            stdin=subprocess.PIPE)
        print(f"recording since {time.time():.3f}", flush=True)
        time.sleep(3.0)
    body = Body(args.robot, args.port)
    steps = [step for name, command, seconds in PLAN
             for step in ((name, command, seconds), ("rest", [0, 0, 0], args.rest))]
    with open(args.out, "w") as out:
        def log(segment, command, sensed, lie):
            out.write(json.dumps(dict(wall=round(time.time(), 3), segment=segment, command=command, lie=lie, **sensed),
                                 default=lambda v: v.item()) + "\n")

        try:
            begun = time.time()
            log("begin", [0, 0, 0], body.tell([0, 0, 0], False), False)
            while time.time() - begun < 8.0:  # stands up (a few s) and settles
                log("standing", [0, 0, 0], body.tell([0, 0, 0], False), False)
                time.sleep(1 / args.rate)
            for name, command, seconds in steps:
                print(f"{time.time() - begun:6.1f}s {name} {command}", flush=True)
                until = time.time() + seconds
                while time.time() < until:
                    sensed = body.tell(command, False)
                    log(name, command, sensed, False)
                    time.sleep(1 / args.rate)
        finally:
            body.tell([0, 0, 0], True)
            lying = time.time()
            while time.time() - lying < 5.0:
                log("lying", [0, 0, 0], body.tell([0, 0, 0], True), True)
                time.sleep(1 / args.rate)
            if recorder:
                recorder.communicate(b"q")
            print(f"done, {args.out}", flush=True)


if __name__ == "__main__":
    main()
