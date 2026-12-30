#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: the body for a higher brain that runs elsewhere (robot/live_brain.py on the Mac). It walks the
gait 25 times a second with the latest commands, lies down and stands up when told, and tells what it senses. Stop the
Hiwonder service first: sudo systemctl stop spiderpi.

    python3 body_server.py gaits/omni5.npz [port=5005] [wrist=260] [arm=550:91:450] [sizes=1:0.15,0:0.05]
        [exposure=100|auto] [charge=PIN] [limit=SECONDS]

limit: one approach only, at most 25 s on foot, with a local stop on silence, low supply, stall or a close echo.
After a local stop the reply is {"stop": reason} instead of a new observation. Use a fresh working directory.
Includes servo health and the camera stream, separate from the control decisions.

One client at a time over TCP, a JSON object a line each way. The client sends {"command": [turn, forward, sideways],
"lie": bool, "end": bool}; the body answers at once with what it sensed since the last message: {"time": s, "heading":
the gyro's yaw summed since the start (radians, left positive, walk_brain.GYRO_SCALE off), "reading": the latest sonar
range (m) or null, "sonar_seq": the number of sonar reads, "tags":
[[id, bearing, distance, normal]] (tag_camera.posed, the distance by the tag's size from sizes=id:side, m), "lying":
bool, "stalled": the walk is a stall now (stall.py: the pitch calm under a forward command), "pitch_spread": the
pitch rate's spread over its window (°/s) or null}. A message with "frame": true gets the camera's latest frame too, as "frame" (a JPEG of quality 85, as
camera_probe.py films, in base64) and "frame_age" (s), for the camera's wall ranges (live_brain.Eyes). With
charge=PIN (BCM; a charging mat's contacts through an optocoupler, robot/charge_sense.py) each answer also has
"charging" (debounced), "contact" (the share of the time in contact since the last answer) and "flickers". Each walk's log
(walk_brain.walk's, with the robot's clock at its start, "began") goes into body-walk-<i>.json, for learning the gait's
physics from the robot. A client that stops talking for STALE seconds gets the robot standing still; "end" or Ctrl-C
lays it down and stops the server. The wrist (servo 24) tilts the claw's camera down so a tag 10 cm high stays in view
from about 0.45 m (robot/drift_test.py); arm=SHOULDER:ELBOW:WRIST puts the whole arm (servos 22-24, the base 21 at 500)
there instead: the camera's wall ranges need session.CAMERA_POSE, where its height and pitch were measured. Lying down,
the robot rests that arm on its body (camera_probe.rest_arm): held up, the elbow and shoulder stayed at 65-75 °C through
the rests (exp262); standing up puts it back.
"""
import base64
import json
import math
import socket
import sys
import threading
import time

import cv2

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402
from smbus2 import SMBus  # noqa: E402

import camera_probe  # noqa: E402
import charge_sense  # noqa: E402
import sonar_probe  # noqa: E402
import stall  # noqa: E402
import tag_camera  # noqa: E402

RECENT = 0.5  # s: a tag detected this recently counts as seen (camera.poses)
import walk_brain  # noqa: E402

STALE = 3.0


class Body:
    def __init__(self, sizes, charge=None):
        self.lock = threading.Lock()
        self.charge = charge
        self.command, self.lie, self.end, self.heard = [0.0, 0.0, 0.0], True, False, time.time()
        self.stop = None
        self.heading, self.reading, self.lying, self.bias = 0.0, None, True, None
        self.sonar_seq = 0
        self.sizes = sizes
        self.start = time.time()
        self.stall = stall.Stall()

    def told(self, message, camera):
        with self.lock:
            if self.stop:
                return {"stop": self.stop}
            self.command = [float(c) for c in message.get("command", [0, 0, 0])]
            self.lie, self.end = bool(message.get("lie", self.lie)), bool(message.get("end", False))
            self.heard = time.time()
            tags = [[int(i), b, d * self.sizes.get(int(i), camera.size) / camera.size, n]
                    for i, b, d, n in camera.poses(within=RECENT)]
            answer = {"time": round(time.time() - self.start, 3), "clock": time.time(), "heading": self.heading,
                      "reading": self.reading, "sonar_seq": self.sonar_seq, "tags": tags, "lying": self.lying,
                      "frames": camera.frames,
                      "hits": camera.hits, "stalled": self.stall.stalled,
                      "pitch_spread": None if self.stall.spread is None else round(self.stall.spread, 2)}
        if self.charge is not None:
            answer.update(self.charge.reading())
        # Outside the lock, which the gait's loop takes 25 times a second.
        if message.get("frame") and camera.frame is not None:
            taken, frame = camera.frame
            answer["frame"] = base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
            answer["frame_age"] = round(time.time() - taken, 3)
        return answer

    def sonar(self, bus):
        reading = sonar_probe.metres(bus)
        with self.lock:
            self.reading = reading
            self.sonar_seq += 1
        return reading

    def turned(self, sample, period):
        if sample is not None and self.bias is not None:
            with self.lock:
                self.heading += math.radians(walk_brain.yaw_rate(sample, self.bias)) * period
                self.stall.add(time.time(), sample[3], self.command[1] if not self.lie else 0.0)


def serve(body, camera, port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("", port))
    server.listen(1)
    while not body.end:
        connection, address = server.accept()
        print("client", address, flush=True)
        with connection, connection.makefile("rw") as stream:
            for line in stream:
                stream.write(json.dumps(body.told(json.loads(line), camera), default=lambda v: v.item()) + "\n")
                stream.flush()
                if body.end:
                    break
        print("client gone", flush=True)


def save_frames(camera, stop):
    last = None
    while not stop.wait(0.10):
        latest = camera.frame
        if latest is not None and latest[0] != last:
            last, frame = latest
            cv2.imwrite(f"eye-{last:.6f}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(path, port=5005, wrist=260, sizes="1:0.15,0:0.05", exposure=100, arm=None, charge=None, limit=None):
    sizes = {int(k): float(v) for k, v in (pair.split(":") for pair in sizes.split(","))}
    pose = [[24, wrist]] if arm is None else [[21, 500]] + [[s, int(v)] for s, v in zip((22, 23, 24), arm.split(":"))]
    camera = tag_camera.TagCamera(exposure=exposure)
    body = Body(sizes, None if charge is None else charge_sense.ChargeSense(charge))
    bus = SMBus(1)
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    if limit is not None:
        import session
        if not 0 < limit <= 25 or not session.ready(session.health(board, "before")):
            camera.close()
            raise SystemExit("not ready for a bounded walk")
    threading.Thread(target=serve, args=(body, camera, port), daemon=True).start()
    brain = walk_brain.load_brain(path)
    print(f"detector {camera.name}, listening on {port}", flush=True)

    def commands(k, reading):
        with body.lock:
            if body.lie or body.end:
                return None
            if limit is not None:
                guard.status = guard.check(board.get_battery(), time.time() - body.heard, body.command[1],
                                           reading, body.stall.stalled)
                if guard.status:
                    body.stop = guard.status
                    body.end = True
                    return None
            return body.command if time.time() - body.heard < STALE else [0.0, 0.0, 0.0]

    walks, rising = 0, False
    if limit is not None:
        stop = threading.Event()
        recorder = threading.Thread(target=save_frames, args=(camera, stop), daemon=True)
        recorder.start()
    try:
        while not body.end:
            if body.lie:
                if limit is not None and time.time() - body.start > 75:
                    break
                if not body.lying:
                    walk_brain.finish(board)
                    if arm is not None:
                        camera_probe.rest_arm(board)
                    body.lying = True
                body.sonar(bus)
                time.sleep(0.2)
                continue
            rising = True
            body.bias = walk_brain.stand_up(board)
            if arm is not None:
                # camera_probe.rest_arm leaves the shoulder released; the SDK's False loads it (camera_probe.arm).
                board.bus_servo_enable_torque(22, False)
            board.bus_servo_set_position(0.5, pose)
            body.lying = rising = False
            if limit is not None:
                guard = session.ReturnLimit(limit)
            began = time.time()
            log = walk_brain.walk(board, brain, 1e6, commands, body.bias, sonar=lambda: body.sonar(bus),
                                  on_sample=body.turned)
            walks += 1
            record = {"began": began, "gyro_bias": [float(b) for b in body.bias], "log": log}
            if limit is not None:
                record.update(stop=guard.status, supply=guard.supply)
                print("end of approach", guard.status, flush=True)
            with open(f"body-walk-{walks}.json", "w") as f:
                json.dump(record, f)
            if limit is not None:
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if rising or not body.lying:
            walk_brain.finish(board)
            if arm is not None:
                camera_probe.rest_arm(board)
        if limit is not None:
            stop.set()
            recorder.join(timeout=1.)
        camera.close()
        if limit is not None:
            session.health(board, "after")
        if body.charge is not None:
            body.charge.close()


if __name__ == "__main__":
    given = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    main(sys.argv[1], int(given.get("port", 5005)), int(given.get("wrist", 260)), given.get("sizes", "1:0.15,0:0.05"),
         None if given.get("exposure") == "auto" else int(given.get("exposure", 100)), given.get("arm"),
         int(given["charge"]) if "charge" in given else None,
         float(given["limit"]) if "limit" in given else None)
