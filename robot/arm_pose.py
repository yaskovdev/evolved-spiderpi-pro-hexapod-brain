"""On the robot: reads the arm's servos 21-25 (base, shoulder, 23, 24, claw) and, given SERVO PULSE, moves that one
there in 1 s and reads them again. Rest pose 497/709/91/325/613; servo 23 below about 90 presses on the body.

    python3 arm_pose.py [SERVO PULSE]
"""
import sys, time
sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board
b = Board(); b.enable_reception(); time.sleep(0.3)
def rd(s):
    for _ in range(5):
        v = b.bus_servo_read_position(s)
        if v: return v[0]
if len(sys.argv) > 2:
    b.bus_servo_set_position(1.0, [[int(sys.argv[1]), int(sys.argv[2])]]); time.sleep(1.3)
print({s: rd(s) for s in (21, 22, 23, 24, 25)})
