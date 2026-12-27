#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: how well the claw camera could see walls, for the camera as a range finder (wiki experiment
77). Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 camera_probe.py pose SHOULDER ELBOW WRIST [exposure=auto|E] [out=pose.jpg] [stand] [lie]
    python3 camera_probe.py shake gaits/omni5.npz COMBOS [still=3] [tread=6] [out=shake.npz]
    python3 camera_probe.py sweep S:E:W[:BASE[:CLAW]],... [exposure=auto|E] [out=/tmp/sweep]
    python3 camera_probe.py film gaits/omni5.npz SECONDS S:E:W [turn=T] [ahead=A] [stop_at=0.4] [out=film.npz]
    python camera_probe.py analyse shake.npz          (on the Mac)

pose: puts the arm (bus servos 22 shoulder, 23 elbow, 24 wrist; the base 21 at 500, the claw 25 kept) where told,
standing if `stand`, waits for it to settle and saves a frame (640 x 480) with the sonar's range in OUT.json; `lie`
lies down after. E is the exposure time in 0.1 ms (V4L2's manual mode); auto is the camera's own.

shake: for each combo SHOULDER:ELBOW:WRIST:EXPOSURE (comma-separated), the arm goes there, the robot stands `still`
seconds, then treads in place (every command 0) `tread` seconds, while a thread records the camera in grey 320 x 240
with each frame's time; the gyro comes from the walk's log. Then it lies down and reads the arm's temperatures (a low
claw may stall a servo against the floor). analyse prints per combo and phase the frame rate, the brightness, the
sharpness (variance of the Laplacian) and the jitter: the image's shift between consecutive frames (phase correlation),
in degrees by the field of 73°.
"""
import json
import sys
import threading
import time

import numpy as np

SIZE = (320, 240)
FOV = 73.0
SETTLE = 1.5
STALL = 25


def open_camera(exposure):
    import cv2
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if exposure == "auto":
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    else:
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        camera.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    return camera


def arm(board, shoulder, elbow, wrist, seconds=1.0, base=500, claw=None):
    # The SDK's names are backwards: enable_torque(s, False) loads the servo, True releases it.
    board.bus_servo_enable_torque(22, False)
    given = [[21, int(base)], [22, int(shoulder)], [23, int(elbow)], [24, int(wrist)]]
    board.bus_servo_set_position(seconds, given + ([[25, int(claw)]] if claw is not None else []))
    time.sleep(seconds + 0.3)


def rest_arm(board):
    """The arm to rest with the claw closed. There it lies on the body, and the shoulder (22), told to hold it there,
    pushes the body and heats to 60 °C; released, it stays where it is and cools. The base keeps its turn: turned
    back ahead after a walk into a wall, the claw would hit the wall."""
    base = board.bus_servo_read_position(21)
    arm(board, 709, 91, 327, 1.0, base=min(max(base[0], 0), 1000) if base else 500, claw=613)
    import walk_brain
    walk_brain.hold_arm(board)
    board.bus_servo_enable_torque(22, True)


def arm_read(board):
    read = {}
    for s in (21, 22, 23, 24, 25):
        value = board.bus_servo_read_position(s)
        read[s] = value[0] if value else None
    return read


def board_and_sonar():
    sys.path.append("/home/pi/spiderpi")
    from common.ros_robot_controller_sdk import Board
    from smbus2 import SMBus
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    return board, SMBus(1)


def sonar_median(bus, n=7):
    import sonar_probe
    values = [v for v in (sonar_probe.metres(bus) for _ in range(n)) if v is not None]
    return float(np.median(values)) if values else None


def pose(shoulder, elbow, wrist, exposure="auto", out="pose.jpg", stand=False, lie=False):
    import cv2
    import walk_brain
    board, bus = board_and_sonar()
    if stand:
        walk_brain.stand_up(board)
    arm(board, shoulder, elbow, wrist)
    camera = open_camera(exposure)
    # The first frames are dark while the exposure settles, and the arm still sways.
    end = time.time() + SETTLE
    frame = None
    while time.time() < end or frame is None:
        ok, grabbed = camera.read()
        if ok:
            frame = grabbed
    camera.release()
    cv2.imwrite(out, frame)
    entry = {"arm": arm_read(board), "asked": [int(shoulder), int(elbow), int(wrist)], "exposure": exposure,
             "sonar": sonar_median(bus), "stand": stand, "mean": float(frame.mean())}
    if lie:
        walk_brain.lie_down(board)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(entry, f)
    print(json.dumps(entry), flush=True)


def sweep(poses, exposure="auto", out="/tmp/sweep"):
    """Standing, puts the arm into each SHOULDER:ELBOW:WRIST[:BASE[:CLAW]] in turn (the base 21 by default at 500, the
    claw 25 left as it is) and saves a frame (OUT_S_E_W[_BASE[_CLAW]].jpg); a servo that
    stops more than STALL pulses short of where it was told is held where it is (it would heat against what stops it).
    The arm goes back to rest and the robot lies down at the end; OUT.json has each pose's reads, sonar and stalls."""
    import cv2
    import servo_temps
    import walk_brain
    board, bus = board_and_sonar()
    walk_brain.stand_up(board)
    camera = open_camera(exposure)
    log = []
    try:
        for given in poses.split(","):
            values = [int(v) for v in given.split(":")]
            shoulder, elbow, wrist = values[:3]
            base = values[3] if len(values) > 3 else 500
            claw = values[4] if len(values) > 4 else None
            arm(board, shoulder, elbow, wrist, 0.8, base, claw)
            read = arm_read(board)
            told = {21: base, 22: shoulder, 23: elbow, 24: wrist, 25: claw}
            stalled = [s for s, v in told.items() if v is not None and read[s] is not None and abs(read[s] - v) > STALL]
            if stalled:
                board.bus_servo_set_position(0.2, [[s, read[s]] for s in stalled])
            end = time.time() + 0.8
            while time.time() < end:
                ok, frame = camera.read()
            cv2.imwrite(f"{out}_{'_'.join(str(v) for v in values)}.jpg", frame)
            log.append({"pose": values, "arm": read, "stalled": stalled, "sonar": sonar_median(bus, 3)})
            print(json.dumps(log[-1]), flush=True)
    finally:
        camera.release()
        rest_arm(board)
        walk_brain.lie_down(board)
        servo_temps.main("after sweep", board=board)
        with open(out + ".json", "w") as f:
            json.dump(log, f)


def film(path, seconds, given_pose, exposure="auto", turn=0.0, ahead=0.0, stop_at=0.4, out="film.npz"):
    """Walks with the omni brain at PATH for SECONDS with the arm at SHOULDER:ELBOW:WRIST[:BASE[:CLAW]] (or turn:BASE,
    only the base turned), turning at TURN and going forward at AHEAD (the brain's commands; forward only while the
    sonar reads more than STOP_AT m), filming in colour (640 x 480, JPEG) with each frame's time; OUT.npz also has
    the walk's log (sonar, IMU) on the same clock."""
    import cv2
    import servo_temps
    import sonar_probe
    import walk_brain
    board, bus = board_and_sonar()
    frames, times, stop = [], [], threading.Event()

    def record():
        camera = open_camera(exposure)
        try:
            while not stop.is_set():
                ok, frame = camera.read()
                if ok:
                    times.append(time.time())
                    frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
        finally:
            camera.release()

    brain = walk_brain.load_brain(path)
    log, start = [], None
    try:
        bias = walk_brain.stand_up(board)
        joints = given_pose.split(":")
        if joints[0] == "turn":
            # Only the base turns; the other joints stay where they are, held by stand_up.
            board.bus_servo_set_position(1.0, [[21, int(joints[1])]])
            time.sleep(1.3)
        else:
            arm(board, *joints[:3], base=joints[3] if len(joints) > 3 else 500,
                claw=joints[4] if len(joints) > 4 else None)
        thread = threading.Thread(target=record, daemon=True)
        thread.start()
        time.sleep(SETTLE)
        start = time.time()
        log = walk_brain.walk(board, brain, seconds,
                              lambda k, r: [turn, ahead if r is None or r > stop_at else 0.0, 0.0], bias,
                              sonar=lambda: sonar_probe.metres(bus))
        stop.set()
        thread.join(2.0)
    finally:
        stop.set()
        walk_brain.finish(board)
        rest_arm(board)
        servo_temps.main("after film", board=board)
        meta = {"gait": path, "pose": given_pose, "turn": turn, "ahead": ahead, "start": start,
                "arm": arm_read(board), "log": log}
        np.savez(out, meta=json.dumps(meta), times=np.array(times),
                 frames=np.array([np.frombuffer(f, np.uint8) for f in frames], dtype=object))
        print(len(frames), "frames", flush=True)


def recorder(exposure, frames, times, stop):
    import cv2
    camera = open_camera(exposure)
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if ok:
                times.append(time.time())
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA))
    finally:
        camera.release()


def shake(path, combos, still=3.0, tread=6.0, out="shake.npz"):
    import servo_temps
    import walk_brain
    board, bus = board_and_sonar()
    saved = {}
    meta = []
    try:
        for i, combo in enumerate(combos.split(",")):
            shoulder, elbow, wrist, exposure = combo.split(":")
            walk_brain.stand_up(board)
            arm(board, shoulder, elbow, wrist)
            frames, times, stop = [], [], threading.Event()
            thread = threading.Thread(target=recorder, args=(exposure, frames, times, stop), daemon=True)
            thread.start()
            time.sleep(SETTLE)
            phases = [time.time()]
            time.sleep(still)
            phases.append(time.time())
            walk = f"shake-walk-{i}.json"
            walk_brain.main(path, tread, hold=True, turns="0", ahead="0", aside="0", out=walk, board=board)
            phases.append(time.time())
            stop.set()
            thread.join(2.0)
            log = json.load(open(walk))["log"]
            meta.append({"combo": combo, "arm": arm_read(board), "sonar": sonar_median(bus), "phases": phases,
                         "gyro": [[row[0], *(row[3][3:] if row[3] else [None] * 3)] for row in log]})
            saved[f"frames{i}"] = np.array(frames, np.uint8)
            saved[f"times{i}"] = np.array(times)
            print(combo, len(times), "frames", flush=True)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        walk_brain.lie_down(board)
        servo_temps.main("after shake", board=board)
        np.savez_compressed(out, meta=json.dumps(meta), **saved)


def analyse(path):
    import cv2
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    degrees = FOV / SIZE[0]
    print(f"{'combo':22s} {'phase':6s} {'fps':>5s} {'bright':>6s} {'sharp':>7s} {'jitter°':>8s} {'p90°':>6s}")
    for i, entry in enumerate(meta):
        frames, times = data[f"frames{i}"], data[f"times{i}"]
        start, treading, end = entry["phases"]
        for name, (a, b) in (("still", (start, treading)), ("tread", (treading, end))):
            pick = np.where((times >= a) & (times < b))[0]
            if len(pick) < 3:
                print(f"{entry['combo']:22s} {name:6s} too few frames")
                continue
            chosen = frames[pick].astype(np.float32)
            rate = (len(pick) - 1) / (times[pick[-1]] - times[pick[0]])
            sharp = np.mean([cv2.Laplacian(f, cv2.CV_32F).var() for f in chosen])
            window = cv2.createHanningWindow(SIZE, cv2.CV_32F)
            shifts = [np.hypot(*cv2.phaseCorrelate(chosen[k], chosen[k + 1], window)[0]) for k in range(len(pick) - 1)]
            print(f"{entry['combo']:22s} {name:6s} {rate:5.1f} {chosen.mean():6.1f} {sharp:7.1f} "
                  f"{np.mean(shifts) * degrees:8.2f} {np.percentile(shifts, 90) * degrees:6.2f}")


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    given = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in rest if "=" in a}
    plain = [a for a in rest if "=" not in a]
    if command == "pose":
        pose(*plain[:3], given.get("exposure", "auto"), given.get("out", "pose.jpg"), "stand" in plain, "lie" in plain)
    elif command == "shake":
        shake(plain[0], plain[1], float(given.get("still", 3)), float(given.get("tread", 6)),
              given.get("out", "shake.npz"))
    elif command == "sweep":
        sweep(plain[0], given.get("exposure", "auto"), given.get("out", "/tmp/sweep"))
    elif command == "film":
        film(plain[0], float(plain[1]), plain[2], given.get("exposure", "auto"), float(given.get("turn", 0)),
             float(given.get("ahead", 0)), float(given.get("stop_at", 0.4)), given.get("out", "film.npz"))
    elif command == "analyse":
        analyse(plain[0])
