#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro itself, with its stock Hiwonder SDK, and records what the simulation needs to know about the
real robot into sdk_gait_capture.json:

1. Calibration: the servo positions (0-1000) in the stand of the SDK, ik.initial_pos, whose feet positions are known.
2. The walking of the SDK: every servo command, with its time, while ik.go_forward walks (its library is encrypted, so
   this is the only way to see its gait).
3. Servo dynamics: the commanded and the measured positions of one leg while the robot walks again.

The robot walks forward about 20 cm in total: put it on the floor with room in front. Stop the Hiwonder service first,
it holds the serial port: sudo systemctl stop spiderpi (and start it again afterwards).
"""
import json
import sys
import threading
import time

for path in ("/home/pi/spiderpi", "/home/pi/SpiderPi", "/home/pi/spiderpi/spiderpi_sdk/common_sdk"):
    sys.path.append(path)
from common.ros_robot_controller_sdk import Board

try:
    from common import kinematics
except ImportError:
    import kinematics

LEG_SERVOS = list(range(1, 19))
TRACE_SERVOS = (1, 2, 3)
STRIDE, SPEED, CYCLES = 50, 80, 2


def read_positions(board, ids):
    positions = {}
    for i in ids:
        p = board.bus_servo_read_position(i)
        positions[i] = p[0] if p else None
    return positions


def main():
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    capture = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stride": STRIDE, "speed": SPEED, "cycles": CYCLES}

    commands = []
    t0 = [time.time()]
    original = board.bus_servo_set_position

    def logged(duration, positions):
        commands.append([round(time.time() - t0[0], 4), duration, [list(p) for p in positions]])
        return original(duration, positions)

    board.bus_servo_set_position = logged

    ik = kinematics.IK(board)
    capture["initial_pos"] = [list(map(float, leg)) for leg in ik.initial_pos]
    capture["ik_attributes"] = {k: repr(v)[:300] for k, v in vars(ik).items() if not k.startswith("_")}

    print("Standing up in ik.initial_pos")
    ik.stand(ik.initial_pos, t=1000)
    time.sleep(2)
    capture["stand_commands"] = commands[:]
    capture["stand_measured"] = read_positions(board, LEG_SERVOS)
    print("Stand:", capture["stand_measured"])

    print(f"Walking: ik.go_forward(initial_pos, 2, {STRIDE}, {SPEED}, {CYCLES})")
    commands.clear()
    t0[0] = time.time()
    ik.go_forward(ik.initial_pos, 2, STRIDE, SPEED, CYCLES)
    capture["walk_seconds"] = round(time.time() - t0[0], 3)
    capture["walk_commands"] = commands[:]
    print(f"{len(commands)} commands in {capture['walk_seconds']} s")
    time.sleep(1)

    print("Walking again, measuring servos", TRACE_SERVOS)
    commands.clear()
    trace = []
    done = threading.Event()

    def sample():
        while not done.is_set():
            positions = read_positions(board, TRACE_SERVOS)
            trace.append([round(time.time() - t0[0], 4), [positions[i] for i in TRACE_SERVOS]])

    t0[0] = time.time()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    ik.go_forward(ik.initial_pos, 2, STRIDE, SPEED, CYCLES)
    time.sleep(0.5)
    done.set()
    sampler.join()
    capture["trace_servos"] = TRACE_SERVOS
    capture["trace_commands"] = commands[:]
    capture["trace_measured"] = trace
    print(f"{len(trace)} samples")

    ik.stand(ik.initial_pos, t=500)
    with open("sdk_gait_capture.json", "w") as f:
        json.dump(capture, f, indent=1)
    print("Saved sdk_gait_capture.json")


if __name__ == "__main__":
    main()
