import sys, time, json, threading
sys.path.insert(0, "/home/pi/brain"); sys.path.append("/home/pi/spiderpi")
from common.ros_robot_controller_sdk import Board
import walk_brain, tag_camera
b = Board(); b.enable_reception(); time.sleep(0.5)
cam = tag_camera.TagCamera(size=0.035, scale=2)
log = {"tags": [], "walks": []}
run = True
def watch():
    last = 0
    while run:
        if cam.taken != last:
            last = cam.taken; log["tags"].append([cam.taken, cam.tags()])
        time.sleep(0.02)
th = threading.Thread(target=watch, daemon=True); th.start()
try:
    b.bus_servo_set_position(0.5, [[24, 230]]); time.sleep(0.6)
    for name, secs, turns, ahead, aside in (("left", 2, "0", "0", "1"), ("right", 2, "0", "0", "-1")):
        t = time.time()
        walk_brain.main("/home/pi/brain/gaits/omni5.npz", secs, hold=True, turns=turns, ahead=ahead, aside=aside, out=f"/tmp/speed-{name}.json", board=b)
        log["walks"].append([name, t, time.time()])
        time.sleep(1.5)
finally:
    walk_brain.lie_down(b)
    run = False; th.join(); cam.close()
    json.dump(log, open("/tmp/speed.json", "w"))
