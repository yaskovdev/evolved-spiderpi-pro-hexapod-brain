#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: how far the gyro's yaw can be trusted for dead reckoning. Stop the Hiwonder service first:
sudo systemctl stop spiderpi.

    python3 gyro_session.py gaits/omni5.npz [rest=20] [still=60] [walk=10] [out=gyro_session.npz]
    python3 gyro_session.py gaits/omni5.npz part=C [still=300] [laps=5] [plan=L1,R1] [out=gyro_turns.npz]

Part A: lies with the servos released for rest minutes, logging the raw IMU about 50 times a second, the CPU's
temperature and the battery (for the Allan deviation of the yaw rate: how long a bias must be averaged and how far
it wanders). Part B: stands, takes the yaw bias over still seconds standing, walks the script below for walk minutes
(turns both ways, steps forward, back and aside, so it stays near where it began), summing the yaw with that bias, then
turns back until the sum reads 0 and stands still seconds more (the bias again, warm) before lying down. Lay a tape
line along the body before part B: the angle between the body and the line at the end is the summed yaw's error.
Saves both parts' samples (time, ax, ay, az, gx, gy, gz) into out after each part. Part C (see turns) stands, then
turns in place or walks there part by part, stopping after each part until a file named go appears in the working
directory (touch go over ssh once the angle to the tape is measured). The yaw is summed from the raw gyro, without
walk_brain.GYRO_SCALE, so a session measures the whole scale (robot/scale_fit.py).
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

import walk_brain  # noqa: E402
from heat_test import volts  # noqa: E402

RATE = 50
# (seconds, turn, forward, sideways): about as much turning left as right, as much forward as back.
SCRIPT = [(4, 0, 0.6, 0), (8, 1, 0, 0), (4, 0, -0.6, 0), (6, -1, 0, 0), (3, 0, 0, 0.6), (3, 0, 0, -0.6),
          (5, -1, 0, 0), (3, 0, 0, 0)]
CYCLE = sum(s for s, *_ in SCRIPT)
# Back to the summed yaw's 0: a turn command this large per radian off, at least MIN (smaller hardly moves the gait).
# Timed parts swing this way and back, this many seconds each way.
SWING, SWING_COMMAND = 5, 0.6
BACK_GAIN, MIN_TURN, BACK_WITHIN, BACK_HOLD, BACK_FOR = 2.0, 0.3, math.radians(1.0), 2.0, 40.0


def cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def scripted(t):
    t %= CYCLE
    for seconds, *given in SCRIPT:
        if t < seconds:
            return [float(g) for g in given]
        t -= seconds
    return [0.0, 0.0, 0.0]


def record(board, seconds, notes):
    """The raw IMU samples (time, six values) for the seconds, about RATE a second; every 10 s a note of the CPU's
    temperature and the battery."""
    rows, start, noted = [], time.time(), -10.0
    board.get_imu()
    while time.time() - start < seconds:
        sample = walk_brain.imu(board, 0.05)
        now = time.time()
        if sample is not None:
            rows.append([now, *sample])
        if now - start - noted >= 10:
            noted = now - start
            notes.append([now, cpu_temperature(), volts(board)])
        time.sleep(max(0.0, 1 / RATE - (time.time() - now)))
    return np.array(rows)


def main(path, rest=20.0, still=60.0, walk=10.0, out="gyro_session.npz"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    brain = walk_brain.load_brain(path)
    saved, notes, result = {}, [], {"rest_min": rest, "still_s": still, "walk_min": walk, "script": SCRIPT}

    def save():
        np.savez(out, notes=np.array(notes, dtype=float), result=json.dumps(result), **saved)

    try:
        walk_brain.lie_down(board)
        print(f"A: lying {rest} min", flush=True)
        saved["rest"] = record(board, rest * 60, notes)
        save()
        print("A done: mean gz", round(float(saved["rest"][:, 6].mean()), 4), "deg/s", flush=True)

        walk_brain.stand_up(board)
        print(f"B: standing {still} s for the bias", flush=True)
        saved["before"] = record(board, still, notes)
        bias = saved["before"][:, 4:7].mean(axis=0)
        result["bias_before"] = bias.tolist()
        state = {"heading": 0.0, "last": None, "began": time.time(), "back": None, "held": None}
        walked = []

        def on_sample(sample, period):
            now = time.time()
            if sample is not None:
                walked.append([now, *sample])
                if state["last"] is not None:
                    state["heading"] += math.radians(sample[5] - bias[2]) * (now - state["last"])
                state["last"] = now

        def commands(k, reading):
            now = time.time()
            if now - state["began"] < walk * 60:
                return scripted(now - state["began"])
            if state["back"] is None:
                state["back"] = now
                result["heading_at_end_deg"] = math.degrees(state["heading"])
                print("turning back from", round(result["heading_at_end_deg"], 1), "deg", flush=True)
            off = -state["heading"]
            if abs(off) < BACK_WITHIN:
                state["held"] = state["held"] or now
                if now - state["held"] > BACK_HOLD or now - state["back"] > BACK_FOR:
                    return None
                return [0.0, 0.0, 0.0]
            state["held"] = None
            if now - state["back"] > BACK_FOR:
                return None
            turn = max(-1.0, min(1.0, BACK_GAIN * off))
            return [math.copysign(max(abs(turn), MIN_TURN), turn), 0.0, 0.0]

        print(f"B: walking {walk} min", flush=True)
        walk_brain.walk(board, brain, walk * 60 + BACK_FOR + 10, commands, bias, on_sample=on_sample)
        saved["walk"] = np.array(walked)
        result["heading_left_deg"] = math.degrees(state["heading"])
        walk_brain.finish(board, hold=True)
        print("B: summed yaw now", round(result["heading_left_deg"], 2), "deg; standing", still, "s", flush=True)
        saved["after"] = record(board, still, notes)
        result["bias_after"] = saved["after"][:, 4:7].mean(axis=0).tolist()
        walk_brain.lie_down(board)
        save()
        print("bias before", np.round(bias, 4), "after", np.round(result["bias_after"], 4), flush=True)
        print("measure the body's angle to the tape line now", flush=True)
    except KeyboardInterrupt:
        walk_brain.lie_down(board)
        print("stopped")
    finally:
        save()


def turns(path, still=300.0, laps=5, out="gyro_turns.npz", plan="L1,R1"):
    """Part C, in place: stands still seconds (the bias, from its first minute, against the rest), then turns left
    until the summed yaw reads laps full turns, stops for the angle to the tape to be measured (a file named go goes on), then
    turns right as far back. A scale differing by direction shows as the two measured angles differing. plan: the
    turns in order, each L or R and the largest turn command (L1,L0.5: left at full speed, then left at half: a scale
    error grows with the angle, a bias' with the time). F, S or Z and seconds: that long forward and back (or to
    either side, or treading on the spot with no command), SWING seconds each way, for the bias each gait adds."""
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    brain = walk_brain.load_brain(path)
    saved, notes, result = {}, [], {"still_s": still, "laps": laps}

    def save():
        np.savez(out, notes=np.array(notes, dtype=float), result=json.dumps(result), **saved)

    try:
        walk_brain.stand_up(board)
        print(f"C: standing {still} s", flush=True)
        saved["still"] = record(board, still, notes)
        first = saved["still"]
        bias = first[first[:, 0] < first[0, 0] + 60, 4:7].mean(axis=0)
        result["bias"] = bias.tolist()
        save()
        for i, part in enumerate(plan.split(",")):
            timed = part[0] in "FSZ"
            sign, fastest = (1.0 if part[0] == "L" else -1.0), (1.0 if timed else float(part[1:]))
            name = f"{i}{part}" if plan != "L1,R1" else ("left", "right")[i]
            state = {"heading": 0.0, "last": None}
            samples = []
            goal = sign * 360.0 * laps

            def on_sample(sample, period):
                now = time.time()
                if sample is not None:
                    samples.append([now, *sample])
                    if state["last"] is not None:
                        state["heading"] += (sample[5] - bias[2]) * (now - state["last"])
                    state["last"] = now

            def commands(k, reading):
                if timed:
                    if k >= float(part[1:]) * walk_brain.CONTROL_HZ:
                        return None
                    way = SWING_COMMAND if (k // (SWING * walk_brain.CONTROL_HZ)) % 2 == 0 else -SWING_COMMAND
                    return [0.0, way if part[0] == "F" else 0.0, way if part[0] == "S" else 0.0]
                off = goal - state["heading"]
                if abs(off) < 1.0:
                    return None
                turn = max(-fastest, min(fastest, off / 30.0))
                return [math.copysign(max(abs(turn), MIN_TURN), turn), 0.0, 0.0]

            walk_brain.walk(board, brain, float(part[1:]) + 5 if timed else 120 / fastest, commands, bias, on_sample=on_sample)
            walk_brain.finish(board, hold=True)
            saved[name] = np.array(samples)
            result[name + "_summed_deg"] = state["heading"]
            save()
            print(f"C {name}: summed {state['heading']:.1f} deg; measure the angle to the tape, then touch go", flush=True)
            while not os.path.exists("go"):
                time.sleep(0.5)
            os.remove("go")
        walk_brain.lie_down(board)
    except KeyboardInterrupt:
        walk_brain.lie_down(board)
        print("stopped")
    finally:
        save()


if __name__ == "__main__":
    given = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    if given.get("part") == "C":
        turns(sys.argv[1], float(given.get("still", 300)), int(given.get("laps", 5)),
              given.get("out", "gyro_turns.npz"), given.get("plan", "L1,R1"))
        sys.exit()
    main(sys.argv[1], float(given.get("rest", 20)), float(given.get("still", 60)), float(given.get("walk", 10)),
         given.get("out", "gyro_session.npz"))
