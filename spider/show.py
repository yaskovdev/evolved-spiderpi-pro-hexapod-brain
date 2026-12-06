"""
Records a GIF of an evolved brain walking with the nominal physics: python -m spider.show runs/X/champion.npz [out.gif]
[terrain], where terrain is the height of the bumps of rough ground (m).
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from spider.walker import CONTROL_HZ, Walker


def main(path, out=None, terrain=0.0, seconds=8.0, fps=CONTROL_HZ, width=560, height=360):
    terrain = float(terrain)
    saved = np.load(path)
    walker = Walker(rough=terrain > 0)
    renderer = mujoco.Renderer(walker.model, height, width)
    camera = mujoco.MjvCamera()
    camera.distance = 1.1
    camera.elevation = -22
    frames = []

    def on_step(d):
        if not frames and terrain:
            mujoco.mjr_uploadHField(walker.model, renderer._mjr_context, walker.model.hfield("terrain").id)
        camera.lookat[:] = (d.qpos[0], d.qpos[1], 0.08)
        camera.azimuth = 150 - 40 * len(frames) / (seconds * fps)
        renderer.update_scene(d, camera)
        frames.append(Image.fromarray(renderer.render()).quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    kind = str(saved["brain"]) if "brain" in saved else "flat"
    fitness = walker.episode(saved["params"], int(saved["hidden"]), 0, seconds, randomise=False, on_step=on_step,
                             kind=kind, terrain=terrain)
    renderer.close()
    out = Path(out or Path(path).with_suffix(".gif"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, fitness {fitness:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
