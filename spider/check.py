"""Checks the model: does it stand in the default pose, and does the stock gait of the Hiwonder SDK move it forward?"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from spider.model import LEGS, SERVO_TORQUE, build_xml, stand_pose
from spider.stock import Gait

ROOT = Path(__file__).resolve().parent.parent


def load():
    xml = build_xml()
    (ROOT / "spiderpi_pro.xml").write_text(xml)
    return mujoco.MjModel.from_xml_string(xml)


def put_in_stand(model, data):
    pose = np.array(stand_pose()).ravel()
    data.qpos[7:] = pose
    data.ctrl[:] = pose
    data.qpos[2] = 0.13
    mujoco.mj_forward(model, data)
    return pose


def tilt_degrees(data):
    w, x, y, z = data.qpos[3:7]
    up_z = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def render(model, data, path, distance=0.9):
    try:
        renderer = mujoco.Renderer(model, 480, 720)
    except Exception as e:
        print(f"No rendering: {e}")
        return
    camera = mujoco.MjvCamera()
    camera.lookat[:] = data.qpos[:3]
    camera.distance = distance
    camera.azimuth = 135
    camera.elevation = -25
    renderer.update_scene(data, camera)
    from PIL import Image
    Image.fromarray(renderer.render()).save(path)
    renderer.close()


def main():
    model = load()
    data = mujoco.MjData(model)
    print(f"Mass {sum(model.body_mass):.2f} kg, {model.nu} servos, stand pose (deg):")
    pose = put_in_stand(model, data)
    for (name, _, _), angles in zip(LEGS, np.degrees(pose).reshape(6, 3)):
        print(f"  {name}: coxa {angles[0]:6.1f} femur {angles[1]:6.1f} tibia {angles[2]:6.1f}")

    while data.time < 3:
        mujoco.mj_step(model, data)
    torques = np.abs(data.actuator_force)
    touching = [name for name, _, _ in LEGS if data.sensor(f"{name}_touch").data[0] > 0]
    print(f"Standing: height {data.qpos[2] * 1000:.1f} mm, tilt {tilt_degrees(data):.1f} deg, feet on the ground "
          f"{len(touching)}, max servo torque {torques.max():.2f} N*m of {SERVO_TORQUE}")
    render(model, data, ROOT / "stand.png")

    gait = Gait("sdk")
    start = data.qpos[:2].copy()
    t0 = data.time
    peak = 0.0
    while data.time < t0 + 5:
        data.ctrl[:] = gait(data.time - t0)
        mujoco.mj_step(model, data)
        peak = max(peak, np.abs(data.actuator_force).max())
    moved = data.qpos[:2] - start
    print(f"Gait of the SDK for 5 s: moved {moved[0] * 1000:.0f} mm forward, {moved[1] * 1000:.0f} mm sideways, "
          f"tilt {tilt_degrees(data):.1f} deg, height {data.qpos[2] * 1000:.0f} mm, peak torque {peak:.2f} N*m")
    render(model, data, ROOT / "walk.png")

    steps = 20000
    data2 = mujoco.MjData(model)
    put_in_stand(model, data2)
    import time
    t = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(model, data2)
    seconds = time.perf_counter() - t
    print(f"Speed: {steps / seconds:.0f} steps/s on one core, {steps * model.opt.timestep / seconds:.0f}x real time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
