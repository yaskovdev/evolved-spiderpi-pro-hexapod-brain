"""Exp317. A colour-only eye attached to the moving body, separate from the dynamics and scorer."""
import math

import cv2
import mujoco
import numpy as np

from robot import mat_detector, rim
from robot.floor_replay import eyes_video, floor_seg, live_brain
from spider import forage2d, model

HEIGHT, WIDTH = 2 * mat_detector.CY, 2 * mat_detector.CX
PITCH = math.radians(live_brain.CAMERA_PITCH)
FOV = 2 * math.atan(mat_detector.CY / mat_detector.F)
MOUNT = (forage2d.CAMERA_X, 0., live_brain.CAMERA_HEIGHT - model.STAND_HEIGHT)


def mount(spec):
    # MuJoCo looks along -Z, with X right and Y up. Body X is forward and Y left.
    spec.body("body").add_camera(name="eye", pos=MOUNT, fovy=math.degrees(FOV),
                                 xyaxes=[0., -1., 0., math.sin(PITCH), 0., math.cos(PITCH)])


def boards(m):
    """Replace the simulation's checkerboard without copying any pixels from the recordings."""
    grid = m.texture("grid")
    h, w = int(grid.height[0]), int(grid.width[0])
    y, x = np.indices((h, w))
    plank = w // 8
    rng = np.random.default_rng(317)
    shade = rng.uniform(-12, 12, 8)[x // plank] + rng.normal(0., 3., (h, w))
    shade += cv2.resize(rng.normal(0., 6., (16, w)), (w, h), interpolation=cv2.INTER_LINEAR)
    shade[(x % plank == 0) | ((y + (x // plank) * 137) % h == 0)] -= 24
    pixels = np.clip([148, 103, 76] + shade[..., None], 0, 255).astype(np.uint8)
    address = int(grid.adr[0])
    m.tex_data[address:address + pixels.size] = pixels.ravel()


def exposure(times, stamp):
    """Index of the last available pose at exposure, never a later tick."""
    i = int(np.searchsorted(times, stamp, side="right")) - 1
    if i < 0:
        raise ValueError("exposure precedes the body history")
    return i


class Camera:
    def __init__(self, room):
        spec = room.spec()
        mount(spec)
        spec.geom("floor").rgba = [1., 1., 1., 1.]
        spec.material("grid").texrepeat = [1., 1.]
        spec.geom("mat").rgba = [.62, .77, .49, 1.]
        # The two capsules are collision envelopes. The jaw silhouette is measured in camera pixels.
        for name in ("mast", "claw"):
            spec.geom(name).group = 5
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 0
        self.options.sitegroup[:] = 0
        self.m = spec.compile()
        boards(self.m)
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(self.m, HEIGHT, WIDTH)

    def close(self):
        self.renderer.close()

    def jpeg(self, q):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="eye", scene_option=self.options)
        frame = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.fillPoly(frame, [rim.OUTLINE], (14, 13, 12))
        frame = cv2.GaussianBlur(frame, (5, 5), 1.2)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("camera JPEG encoding failed")
        return encoded


class Reader:
    """One colour history per walk. The only input from the scene is the JPEG."""

    def __init__(self, seg):
        self.eyes = live_brain.Eyes(True, pitch=PITCH, seg=seg)

    def read(self, jpeg):
        frame, mask = self.eyes.floor(jpeg)
        rays = eyes_video.mask_rays(mask, floor_seg.GAP, self.eyes.h, PITCH, 9)
        found = mat_detector.detect(frame, self.eyes.h, live_brain.CAMERA_PITCH)
        if found is not None and not forage2d.in_mat_sight(*found[:2]):
            found = None
        return live_brain.walls_of(rays, True), found
