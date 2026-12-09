#!/usr/bin/env python3
"""
The arm and its claw (bus servos 21-25, not in the model yet): lying with the legs released, each of the arm's servos
in turn is stepped between pulses within the ranges the SDK's action groups use (wave_and_grip, go_forward_and_grip),
there and back with the move time 0.3 s, then again at once (0 s), and read as fast as the bus allows, for the servos' dynamics and, filmed from above,
the arm's kinematics. Before and after it reads the arm's temperatures. At the end every servo is told to stay where
it is: the SDK's rest pose (500, 760, 100, 250, 500) pushes the arm against the body, and servos 22, 24 and 25 then
stall and heat to 60-72 °C.

    python3 arm_test.py [out=arm_test.json]

The log: {"rest": {servo: pulse}, "temps": [[label, {servo: °C}]], "steps": [{"servo", "from", "to", "move",
"reads": [[t, pulse]]}]}, t from the command.
"""
import json
import sys
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board  # noqa: E402

ARM = (21, 22, 23, 24, 25)
# In this order, the pulses (0-1000 for 240°) to step each servo through, within what the SDK's action groups use and
# in their order: the shoulder (22) lifts the arm off the body before the base (21) turns; the claw (25) is open at 70
# and closed at about 500.
SEQUENCE = ((22, (708, 480, 340, 290, 510)), (21, (500, 350, 200, 500)), (23, (88, 130, 170, 100)),
            (24, (327, 280, 327)), (25, (613, 500, 300, 70, 500)), (22, (510, 708)))
MOVES = (0.3, 0.0)
SETTLE = 1.2


def read(board, servo, tries=3):
    for _ in range(tries):
        value = board.bus_servo_read_position(servo)
        if value:
            return value[0]
    return None


def temps(board):
    out = {}
    for servo in ARM:
        value = board.bus_servo_read_temp(servo)
        out[servo] = value[0] if value else None
    return out


def main(out="arm_test.json"):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    rest = {servo: read(board, servo) for servo in ARM}
    log = {"rest": rest, "temps": [["start", temps(board)]], "steps": []}
    print("rest", rest, "temps", log["temps"][0][1], flush=True)
    try:
        for servo, targets in SEQUENCE:
            for move in MOVES:
                for a, b in zip(targets, targets[1:]):
                    start = time.time()
                    board.bus_servo_set_position(move, [[servo, b]])
                    reads = []
                    while time.time() - start < SETTLE:
                        p = read(board, servo, 1)
                        if p is not None:
                            reads.append([round(time.time() - start, 4), p])
                    log["steps"].append({"servo": servo, "from": a, "to": b, "move": move, "reads": reads})
                    print(f"servo {servo} {a}->{b} move {move}: ended at {reads[-1][1] if reads else None}, "
                          f"{len(reads)} reads", flush=True)
                if move != MOVES[-1]:
                    board.bus_servo_set_position(0.5, [[servo, targets[0]]])
                    time.sleep(0.6)
    finally:
        board.bus_servo_set_position(0.5, [[s, p] for s, p in rest.items() if p is not None])
        time.sleep(0.8)
        # Hold wherever the arm stopped, so that nothing pushes against the body.
        board.bus_servo_set_position(0.2, [[s, read(board, s)] for s in ARM if read(board, s) is not None])
        log["temps"].append(["end", temps(board)])
        print("temps", log["temps"][-1][1], flush=True)
        with open(out, "w") as f:
            json.dump(log, f)


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
