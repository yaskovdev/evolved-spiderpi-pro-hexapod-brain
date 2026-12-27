#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: stands up and walks with an evolved brain for some seconds, the brain running on the robot
25 times a second as in the simulation. Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 walk_brain.py gaits/gait4.npz 4 [level] [hold] [sonar] [turn=L,0,R] [ahead=1,0,-1] [aside=0.5,-1]
        [out=walk_brain.json]

Needs the spider package (brains.py, model.py, stock.py) and sonar_probe.py next to it (robot/deploy.sh copies them).
Reading a servo takes about 2 ms, so all 18 would take the whole control period: each period reads half of them, in
turn (the simulation walks the same with that).
Writes what it read and commanded to walk_brain.json (or out=). With "sonar" it also reads and logs the ultrasonic
range 5 times a second (walking to a wall, the range shows the real speed forward). Ctrl-C stops the walk: the robot
still lies down and the log is written.

The IMU of the board, measured by tilting and turning the robot: its x points right, y forward, z up; the accelerometer
reads g, the gyro degrees a second. The gyro about y (the body's roll) comes only in steps of 15.6 degrees a second,
apparently the low byte lost by the board, and the one about x drifts by a few degrees a second, so its bias is measured
while the robot stands. The brain gets the direction of gravity (from the accelerometer, which also feels the body
accelerating, smoothed as in the simulation) and the turn rates in the body's frame; with "level" it gets a level,
still body (the IMU is still read and logged).

After the walk the robot lowers its body to the floor and releases its servos, to save the battery (released, it would
stand on the friction of its gears, but falls over when touched). With "hold" it keeps standing.

A brain that steers (evolved for the turning task) gets a command: turn=L,0,R splits the walk into equal parts, turning
left (L), going straight (0) and turning right (R) in turn, by default straight all the way. An omni brain also gets
the speed forward (ahead=, 1 forward, -1 back, by default 1) and sideways (aside=, 1 left, by default 0), each a list
that splits the walk into equal parts the same way; turn= takes numbers too.
"""
import json
import math
import sys
import time

import numpy as np

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board
from smbus2 import SMBus

import sonar_probe

from spider.brains import BRAINS, COMMAND, COMMANDS, INPUTS, smoothed_gravity
from spider.model import JOINT_RANGES, stand_pose
from spider.stock import CALIBRATION

CONTROL_HZ = 25
CLOCK_HZ = 1.5
# The sonar is read every 5 periods (5 times a second), to leave the period's time to the servos.
SONAR_EVERY = 5
# The hips' height lying down: the body, 44 mm thick, just above the floor.
LIE_HEIGHT = 0.03

SERVOS = [s for servos, _, _ in CALIBRATION for s in servos]
ARM = (21, 22, 23, 24, 25)
K = np.array([k for _, ks, _ in CALIBRATION for k in ks])
B = np.array([b for _, _, bs in CALIBRATION for b in bs])
LOW = np.radians([JOINT_RANGES[p][0] for _ in range(6) for p in ("coxa", "femur", "tibia")])
HIGH = np.radians([JOINT_RANGES[p][1] for _ in range(6) for p in ("coxa", "femur", "tibia")])


def pulses(angles):
    return np.clip(np.round(K * angles + B), 0, 1000).astype(int)


def command(board, angles, seconds):
    board.bus_servo_set_position(seconds, [[s, int(p)] for s, p in zip(SERVOS, pulses(angles))])


def imu(board, wait=0.1):
    """The latest sample of the IMU: (ax, ay, az, gx, gy, gz). The board keeps one sample and drops newer ones until it
    is read, so read it once beforehand to get a fresh one."""
    end = time.time() + wait
    while time.time() < end:
        sample = board.get_imu()
        if sample:
            return np.array(sample)
        time.sleep(0.002)
    return None


def gyro_bias(board, seconds=1.0):
    samples = []
    end = time.time() + seconds
    while time.time() < end:
        sample = imu(board)
        if sample is not None:
            samples.append(sample[3:])
    return np.mean(samples, axis=0)


# The gyro reads turns about the vertical this much short (fraction; the scale session, robot/scale_fit.py, 2026-12-25).
GYRO_SCALE = -0.0091


def yaw_rate(sample, bias):
    """The turn rate about the vertical, degrees a second, left positive: the gyro's z less its bias, its scale off."""
    return (sample[5] - bias[2]) / (1 + GYRO_SCALE)


def body_imu(sample, bias):
    """The acceleration (g) and the turn rates (radians a second, divided by 5 as the simulation feeds them) in the
    body's frame: x forward, y left, z up."""
    ax, ay, az = sample[:3]
    gx, gy, _ = np.radians(sample[3:] - bias)
    return np.array([ay, -ax, az]), np.array([gy, -gx, math.radians(yaw_rate(sample, bias))]) / 5


def lie_down(board):
    """Lowers the body to the floor and releases the servos."""
    command(board, np.array(stand_pose(LIE_HEIGHT)).ravel(), 1.5)
    time.sleep(1.7)
    for s in SERVOS:
        # The SDK has it the other way round: enable releases the servo.
        board.bus_servo_enable_torque(s, 1)


def plan(values):
    """A list of commands, one per equal part of the walk: numbers, or L (1) and R (-1)."""
    return [{"L": 1.0, "R": -1.0}.get(c) or float(c) for c in values.split(",")]


def hold_arm(board):
    """Commands the arm's servos (21-25) to where they are. At boot the SDK sends the arm a rest pose it cannot reach;
    three of its servos then stall against it and heat to 60-72 °C (robot session of 2026-12-09)."""
    for s in ARM:
        for _ in range(3):
            value = board.bus_servo_read_position(s)
            if value:
                # Moved by hand, a servo can read past its range (-57), which the command cannot carry.
                board.bus_servo_set_position(0.2, [[s, min(max(value[0], 0), 1000)]])
                break


def stand_up(board):
    """Stands up from wherever the legs are; returns the gyro's bias, measured standing still."""
    hold_arm(board)
    command(board, np.array(stand_pose()).ravel(), 1.0)
    time.sleep(1.5)
    return gyro_bias(board)


def walk(board, brain, seconds, commands, bias, level=False, sonar=None, on_sample=None):
    """
    Walks with the brain from the stand for the seconds, 25 periods a second: commands(k, reading) gives the commands
    of period k (turn, forward, sideways), reading being the latest sonar range (m) or None; None ends the walk.
    on_sample(sample, period), if given, gets each period's IMU sample (or None). With sonar (a function
    that reads the range in metres, or None when the read failed), it is read every SONAR_EVERY periods, as the higher
    brain needs it. Returns the log: per period the time, servo pulses read and commanded, the IMU sample, and the
    reading and commands. A Ctrl-C stops the walk, keeping the log.
    """
    stand = np.array(stand_pose()).ravel()
    steps = int(seconds * CONTROL_HZ)
    gravity, spin = None, np.zeros(3)
    angles = stand.copy()
    reading = None
    log = []
    period = 1 / CONTROL_HZ
    start = time.time()
    try:
        for k in range(steps):
            t = k * period
            board.get_imu()
            for i in range(k % 2, 18, 2):
                p = board.bus_servo_read_position(SERVOS[i])
                if p:
                    angles[i] = (p[0] - B[i]) / K[i]
            fresh = sonar is not None and k % SONAR_EVERY == 0
            if fresh:
                reading = sonar()
            given = commands(k, reading)
            if given is None:
                break
            x = np.empty(INPUTS + COMMANDS)
            x[COMMAND:] = given
            x[0], x[1] = math.sin(2 * math.pi * CLOCK_HZ * t), math.cos(2 * math.pi * CLOCK_HZ * t)
            x[2:20] = angles - stand
            sample = imu(board, 0.012)
            if on_sample is not None:
                on_sample(sample, period)
            if sample is not None and not level:
                acceleration, spin = body_imu(sample, bias)
                gravity = smoothed_gravity(gravity, acceleration)
            x[20:23] = (0.0, 0.0, -1.0) if gravity is None else gravity
            x[23:26] = spin
            target = np.clip(stand + brain(x), LOW, HIGH)
            command(board, target, period)
            log.append([round(time.time() - start, 4), pulses(angles).tolist(), pulses(target).tolist(),
                        None if sample is None else np.round(sample, 3).tolist(),
                        reading if fresh else None, np.round(x[COMMAND:], 3).tolist()])
            delay = start + (k + 1) * period - time.time()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("stopped")
    print("walked", round(time.time() - start, 2), "s,", len(log), "periods")
    return log


def finish(board, hold=False):
    """Stops in the stand, then lies down unless hold."""
    command(board, np.array(stand_pose()).ravel(), 0.5)
    time.sleep(0.6)
    if not hold:
        lie_down(board)


def load_brain(path):
    saved = np.load(path, allow_pickle=True)
    kind = str(saved["brain"]) if "brain" in saved.files else "flat"
    return BRAINS[kind](saved["params"], int(saved["hidden"]))


def main(path, seconds, level=False, hold=False, turns="0", ahead="1", aside="0", sonar=False, out="walk_brain.json",
         board=None):
    """board: the one already open, if any (a second Board on the same port garbles both)."""
    brain = load_brain(path)
    if board is None:
        board = Board()
        board.enable_reception()
        time.sleep(0.5)
    plans = [plan(turns), plan(ahead), plan(aside)]
    steps = int(seconds * CONTROL_HZ)
    bus = SMBus(1) if sonar else None
    bias = stand_up(board)
    try:
        log = walk(board, brain, seconds, lambda k, _: [p[min(k * len(p) // steps, len(p) - 1)] for p in plans], bias,
                   level, (lambda: sonar_probe.metres(bus)) if bus else None)
    finally:
        finish(board, hold)
    with open(out, "w") as f:
        json.dump({"gait": path, "seconds": seconds, "level": level, "turns": turns, "ahead": ahead, "aside": aside,
                   "gyro_bias": np.round(bias, 3).tolist(), "servos": SERVOS, "log": log}, f)


if __name__ == "__main__":
    options = sys.argv[3:]
    given = {o.split("=")[0]: o.split("=")[1] for o in options if "=" in o}
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 4.0, "level" in options, "hold" in options,
         given.get("turn", "0"), given.get("ahead", "1"), given.get("aside", "0"), "sonar" in options,
         given.get("out", "walk_brain.json"))
