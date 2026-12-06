"""Records spider.gif: the model walking with the plain tripod gait of spider.check, the camera following it."""
import sys
from pathlib import Path

import mujoco
from PIL import Image

from spider.check import load, put_in_stand, tripod

ROOT = Path(__file__).resolve().parent.parent


def main(seconds=6.0, fps=25, width=560, height=360):
    model = load()
    data = mujoco.MjData(model)
    pose = put_in_stand(model, data)
    while data.time < 1:
        mujoco.mj_step(model, data)
    renderer = mujoco.Renderer(model, height, width)
    camera = mujoco.MjvCamera()
    camera.distance = 1.0
    camera.elevation = -22
    frames = []
    t0 = data.time
    next_frame = t0
    while data.time < t0 + seconds:
        t = data.time - t0
        data.ctrl[:] = pose if t < 0.6 else tripod(pose, t - 0.6)
        mujoco.mj_step(model, data)
        if data.time >= next_frame:
            next_frame += 1 / fps
            camera.lookat[:] = (data.qpos[0], data.qpos[1], 0.08)
            camera.azimuth = 150 - 40 * t / seconds
            renderer.update_scene(data, camera)
            frames.append(Image.fromarray(renderer.render()).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    renderer.close()
    path = ROOT / "spider.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"{path}: {len(frames)} frames, {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
