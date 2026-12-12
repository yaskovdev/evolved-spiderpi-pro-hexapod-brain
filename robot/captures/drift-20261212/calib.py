import sys, time, json, threading
sys.path.insert(0, "/home/pi/brain"); sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board
import walk_brain, tag_camera, cv2
b = Board(); b.enable_reception(); time.sleep(0.5)
b.bus_servo_set_position(0.5, [[24, 230]]); time.sleep(0.6)
cam = tag_camera.TagCamera(size=0.035, fov=62, scale=2)
cam.detect_raw = None
log = {"tags": []}
run = True
orig = tag_camera.located
def keep(corners, width, fov, size):
    keep.last = corners.tolist(); return orig(corners, width, fov, size)
tag_camera.located = keep
def watch():
    last = 0
    while run:
        if cam.taken != last:
            last = cam.taken; t = cam.tags()
            log["tags"].append([cam.taken, t, getattr(keep, "last", None) if t else None])
        time.sleep(0.02)
th = threading.Thread(target=watch, daemon=True); th.start()
turns = ",".join(["0", "0.25"] * 3 + ["0", "-0.25"] * 6 + ["0", "0.25"] * 3 + ["0"])
try:
    log["start"] = time.time()
    walk_brain.main("/home/pi/brain/gaits/omni5.npz", 25, hold=True, turns=turns, ahead="0", aside="0", out="/tmp/calib-walk.json", board=b)
    log["end"] = time.time()
finally:
    walk_brain.lie_down(b)
    run = False; th.join(); cam.close()
    json.dump(log, open("/tmp/calib.json", "w"))
