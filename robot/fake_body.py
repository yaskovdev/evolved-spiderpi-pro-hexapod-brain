"""
A fake robot/body_server.py for checking robot/live_brain.py without the robot: it answers every message as the body
does, standing still with a 1 m echo, the heading 0, and (with --tag) one tag straight ahead at --distance, facing the
camera. At the default distance the robot's centre is on the tag's plate (forage2d.DOCK in front of it, the camera
forage2d.CAMERA_X ahead of the centre), so a brain that lies down there charges. With --film (camera_probe.py film's
.npz) it sends a client that asks for frames the film's, in a loop at their pace, for the camera's wall ranges, and for
the mats of a brain of the tagless world (a film of the green disc, robot/captures/disc-20261227, shows one standing
still where it was filmed, while the brain's pose walks on).

    python robot/fake_body.py [--port 5005] [--tag 7] [--distance 0.32] [--film robot/captures/<session>/<film>.npz]
    python robot/live_brain.py BRAIN --robot 127.0.0.1 --port 5005 --seconds 90
"""
import argparse
import base64
import json
import math
import socket
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--tag", type=int, help="a tag's id: shown straight ahead (none without it)")
    parser.add_argument("--distance", type=float, default=0.32, help="the tag's distance from the camera (m)")
    parser.add_argument("--film", help="a film whose frames go to a client that asks for them")
    args = parser.parse_args()
    tags = [] if args.tag is None else [[args.tag, 0.0, args.distance, math.pi]]
    if args.film:
        film = np.load(args.film, allow_pickle=True)
        times = film["times"] - film["times"][0]
        frames = [base64.b64encode(f.tobytes()).decode() for f in film["frames"]]
        length = times[-1] + np.median(np.diff(times))
    server = socket.create_server(("127.0.0.1", args.port))
    connection, _ = server.accept()
    stream, start = connection.makefile("rw"), time.time()
    for line in stream:
        message = json.loads(line)
        answer = {"time": time.time() - start, "heading": 0.0, "reading": 1.0, "tags": tags, "lying": message["lie"]}
        if args.film and message.get("frame"):
            k = int(np.searchsorted(times, (time.time() - start) % length, side="right")) - 1
            answer.update(frame=frames[k], frame_age=0.0)
        stream.write(json.dumps(answer) + "\n")
        stream.flush()
        if message.get("end"):
            break


if __name__ == "__main__":
    main()
