#!/bin/sh
# Copies what the robot runs into ~/brain on it: the scripts, the spider package's parts they need and the gaits.
#     robot/deploy.sh pi@<robot's address>
set -e
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar cf - --no-xattrs \
    robot/walk_brain.py robot/wander_robot.py robot/sonar_probe.py robot/session.py robot/shutdown.py \
    robot/forage_robot.py robot/tag_camera.py robot/servo_temps.py robot/heat_test.py robot/drift_test.py \
    robot/stand_heat.py robot/arm_test.py robot/robot_cam.py robot/servo_excite.py robot/servo_step.py robot/camera_lag.py robot/body_server.py robot/stall.py robot/charge_sense.py robot/camera_probe.py robot/range_scan.py robot/gyro_session.py robot/battery_session.py \
    spider/__init__.py spider/brains.py spider/model.py spider/stock.py spider/world2d.py spider/forage2d.py \
    gaits/omni3.npz gaits/omni5.npz gaits/wander1.npz gaits/wander2.npz gaits/wander3.npz gaits/mod5.npz gaits/turn3.npz gaits/forage2.npz |
    ssh "$1" 'mkdir -p brain && tar xf - -C brain && mv brain/robot/*.py brain/ && rmdir brain/robot && ls brain'
