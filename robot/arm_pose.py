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
