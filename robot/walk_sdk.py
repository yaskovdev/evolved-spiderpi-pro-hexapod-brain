#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: stands up and walks 10 cycles of the stock SDK gait, ik.go_forward(ik.initial_pos, 2, 50, 80,
10), to measure how far it gets (50 cm by design). Stop the Hiwonder service first: sudo systemctl stop spiderpi.
"""
import sys, time
sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board
from common import kinematics
board = Board(); board.enable_reception(); time.sleep(0.5)
ik = kinematics.IK(board)
ik.stand(ik.initial_pos, t=1000); time.sleep(1.5)
t = time.time(); ik.go_forward(ik.initial_pos, 2, 50, 80, 10); print("walked", round(time.time() - t, 2), "s")
time.sleep(0.5); ik.stand(ik.initial_pos, t=500); time.sleep(0.6)
