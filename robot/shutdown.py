"""Prints the battery voltage and powers the Raspberry Pi off; then the robot can be switched off.

Run on the robot: python3 shutdown.py (or from another computer: ssh pi@<robot> python3 brain/shutdown.py). With
"battery" it only prints the voltage.
"""

import subprocess
import sys
import time

sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board

# The 3-cell battery: 12.6 V full, about 11.1 V nearly empty.
LOW = 11.1


def battery(board, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        millivolts = board.get_battery()
        if millivolts:
            return millivolts / 1000
        time.sleep(0.05)
    return None


def main():
    board = Board()
    board.enable_reception()
    volts = battery(board)
    if volts is None:
        print("battery: no reading")
    else:
        print(f"battery: {volts:.2f} V" + (" - low, charge it" if volts < LOW else ""))
    if sys.argv[1:] == ["battery"]:
        return
    print("powering off; switch the robot off in about 20 s")
    sys.stdout.flush()
    # The SDK's joystick service ignores the stop and holds the shutdown for 90 s.
    subprocess.run(["sudo", "systemctl", "kill", "-s", "KILL", "joystick.service"])
    subprocess.run(["sudo", "poweroff"])


if __name__ == "__main__":
    main()
