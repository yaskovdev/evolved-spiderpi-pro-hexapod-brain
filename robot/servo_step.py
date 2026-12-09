"""
Step responses of the servos, to check the model's servo (spider/model.py: SERVO_TAU, SERVO_SPEED, SERVO_KP) against
the real robot: standing, the robot lifts its right middle leg and steps each of its joints in the air, then puts it
down and steps all the femurs (the body sinks and rises) and all the hips (the body turns) with the feet on the floor.
Every step is commanded with the move time of a walk's period (0.04 s), the hip in the air also at once (0 s); one
servo is read as fast as the bus allows meanwhile. Runs in MuJoCo the same with robot/sim_robot.py.

    python3 servo_step.py [out=servo_step.json]
    python robot/sim_robot.py robot/servo_step.py out=/tmp/servo_step_sim.json
"""
import json
import math
import sys
import time

import numpy as np

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board

from walk_brain import B, K, SERVOS, command, finish, stand_up

from spider.model import stand_pose

LEG = 4
COXA, FEMUR, TIBIA = 3 * LEG, 3 * LEG + 1, 3 * LEG + 2
LIFT = math.radians(35)


def watch(board, servo, seconds):
    """Reads the servo (index into SERVOS) for the seconds: [(t, angle)]."""
    reads = []
    end = time.time() + seconds
    while time.time() < end:
        p = board.bus_servo_read_position(SERVOS[servo])
        if p:
            reads.append((round(time.time(), 4), round(float((p[0] - B[servo]) / K[servo]), 4)))
    return reads


def step(board, base, joints, delta, servo, move, seconds=0.6):
    """Steps the joints by delta (radians) from base and back, reading the servo: a dict for the log."""
    target = base.copy()
    target[joints] += delta
    reads = watch(board, servo, 0.2)
    t_out = time.time()
    command(board, target, move)
    reads += watch(board, servo, seconds)
    t_back = time.time()
    command(board, base, move)
    reads += watch(board, servo, seconds)
    return {"servo": SERVOS[servo], "move": move, "from": float(base[servo]), "to": float(target[servo]),
            "t_out": round(t_out, 4), "t_back": round(t_back, 4), "reads": reads}


def main(out="servo_step.json"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    stand_up(board)
    stand = np.array(stand_pose()).ravel()
    lifted = stand.copy()
    lifted[FEMUR] += LIFT
    tests = {}
    try:
        command(board, lifted, 0.4)
        time.sleep(0.8)
        tests["air-coxa"] = step(board, lifted, [COXA], math.radians(20), COXA, 0.04)
        tests["air-coxa-at-once"] = step(board, lifted, [COXA], math.radians(20), COXA, 0.0)
        tests["air-femur"] = step(board, lifted, [FEMUR], math.radians(20), FEMUR, 0.04)
        tests["air-tibia"] = step(board, lifted, [TIBIA], math.radians(20), TIBIA, 0.04)
        command(board, stand, 0.4)
        time.sleep(0.8)
        tests["floor-femurs"] = step(board, stand, list(range(1, 18, 3)), math.radians(10), FEMUR, 0.04)
        tests["floor-coxas"] = step(board, stand, list(range(0, 18, 3)), math.radians(10), COXA, 0.04)
    finally:
        finish(board)
    with open(out, "w") as f:
        json.dump(tests, f)
    for name, t in tests.items():
        print(name, len(t["reads"]), "reads")


if __name__ == "__main__":
    given = {o.split("=")[0]: o.split("=")[1] for o in sys.argv[1:] if "=" in o}
    main(given.get("out", "servo_step.json"))
