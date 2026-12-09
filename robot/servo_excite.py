"""
Data for learning the servos (an actuator network, or for fitting spider/model.py's servo): standing, the robot
drives its joints with a seeded random signal and logs every command and as many position reads as the bus gives
(about one every 2 ms, the three servos of the leg being driven in turn).

Each leg in turn is lifted and its three joints driven in the air; then, all the feet on the floor, the femurs and
the hips of all the legs together (the load). The signal goes in segments: walk-like (a new target every 0.04 s, a sum
of sines up to 4 Hz, move time 0.04 s), steps (random holds 0.04-0.6 s and move times 0-0.4 s), chirps (0.3 to 5 Hz).
Runs in MuJoCo the same with robot/sim_robot.py, so the real and the simulated servos get the same commands.

    python3 servo_excite.py [seed=1] [air=20] [floor=60] [out=servo_excite.json]
    python robot/sim_robot.py robot/servo_excite.py seed=1 out=/tmp/servo_excite_sim.json

The log: {"seed", "servos", "voltage": [start, end], "commands": [[t, move, angles18]], "reads": [[t, i, angle]]},
angles in radians from the model's zero, i the index into SERVOS.
"""
import json
import math
import sys
import time

import numpy as np

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board

from shutdown import battery
from walk_brain import B, K, SERVOS, command, finish, stand_up

from spider.model import stand_pose

LIFT = math.radians(35)
AIR_AMP = math.radians(18)
FLOOR_AMP = math.radians(8)
SEGMENT = 5.0


class Log:
    def __init__(self, board):
        self.board, self.commands, self.reads, self.k = board, [], [], 0

    def send(self, angles, move):
        command(self.board, angles, move)
        self.commands.append([round(time.time(), 4), move, [round(float(a), 4) for a in angles]])

    def watch(self, servos, until):
        while time.time() < until:
            i = servos[self.k % len(servos)]
            self.k += 1
            p = self.board.bus_servo_read_position(SERVOS[i])
            if p:
                self.reads.append([round(time.time(), 4), i, round(float((p[0] - B[i]) / K[i]), 4)])


def segments(rng, seconds):
    """[(kind, seconds)] filling the time."""
    out, left = [], seconds
    while left > 0.5:
        s = min(SEGMENT, left)
        out.append((rng.choice(["walk", "steps", "chirp"]), s))
        left -= s
    return out


def drive(log, rng, base, joints, amp, seconds, watched):
    """Drives the joints (indices) around base for the seconds with random segments, reading the watched servos."""
    n = len(joints)
    for kind, s in segments(rng, seconds):
        start = time.time()
        if kind == "walk":
            f = rng.uniform(0.3, 4, (3, n))
            a = rng.uniform(0, 1, (3, n))
            a *= amp / np.maximum(a.sum(0), 1e-6)
            ph = rng.uniform(0, 2 * math.pi, (3, n))
            while time.time() - start < s:
                t = time.time() - start
                target = base.copy()
                target[joints] += (a * np.sin(2 * math.pi * f * t + ph)).sum(0)
                log.send(target, 0.04)
                log.watch(watched, time.time() + 0.04)
        elif kind == "steps":
            while time.time() - start < s:
                target = base.copy()
                target[joints] += rng.uniform(-amp, amp, n)
                log.send(target, float(rng.choice([0.0, 0.04, 0.04, 0.1, 0.2, 0.4])))
                log.watch(watched, time.time() + rng.uniform(0.04, 0.6))
        else:
            sign = rng.choice([-1, 1], n)
            while time.time() - start < s:
                t = time.time() - start
                f = 0.3 * (5 / 0.3) ** (t / s)
                target = base.copy()
                target[joints] += amp * sign * math.sin(2 * math.pi * 0.3 * s / math.log(5 / 0.3)
                                                        * ((5 / 0.3) ** (t / s) - 1)) * min(1, 1.5 / f)
                log.send(target, 0.04)
                log.watch(watched, time.time() + 0.04)
        log.send(base, 0.2)
        log.watch(watched, time.time() + 0.3)


def main(seed=1, air=20.0, floor=60.0, out="servo_excite.json"):
    rng = np.random.default_rng(seed)
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    v0 = battery(board)
    stand_up(board)
    stand = np.array(stand_pose()).ravel()
    log = Log(board)
    try:
        for leg in map(int, rng.permutation(6)):
            joints = [3 * leg, 3 * leg + 1, 3 * leg + 2]
            lifted = stand.copy()
            lifted[3 * leg + 1] += LIFT
            log.send(lifted, 0.4)
            log.watch(joints, time.time() + 0.6)
            drive(log, rng, lifted, joints, AIR_AMP, air, joints)
            log.send(stand, 0.4)
            log.watch(joints, time.time() + 0.6)
        for leg in map(int, rng.permutation(6)[:3]):
            femurs, hips = list(range(1, 18, 3)), list(range(0, 18, 3))
            watched = [3 * leg, 3 * leg + 1, 3 * leg + 2]
            drive(log, rng, stand, femurs + hips, FLOOR_AMP, floor / 3, watched)
    finally:
        finish(board)
    data = {"seed": seed, "servos": SERVOS, "voltage": [v0, battery(board)], "commands": log.commands,
            "reads": log.reads}
    with open(out, "w") as f:
        json.dump(data, f)
    print(len(log.commands), "commands,", len(log.reads), "reads, voltage", data["voltage"])


if __name__ == "__main__":
    given = {o.split("=")[0]: o.split("=")[1] for o in sys.argv[1:] if "=" in o}
    main(int(given.get("seed", 1)), float(given.get("air", 20)), float(given.get("floor", 60)),
         given.get("out", "servo_excite.json"))
