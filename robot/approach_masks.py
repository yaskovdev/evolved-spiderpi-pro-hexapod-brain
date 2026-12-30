"""Exp299: save four binary layers per onboard frame, without the photograph or any labels."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from robot import floor_replay as floor, lie_check, mat_replay

SMALL, LARGE, COLOUR, GREEN = 1, 2, 4, 8


class ColourOnly:
    """Leave just the near colour fill, with Eyes' original history and renewal schedule."""

    def mask(self, frame):
        return np.zeros(frame.shape[:2], np.uint8)


def frames(runs, name):
    if name.startswith("w"):
        return mat_replay.CAPTURES / ("frames" + name[1:])
    return runs / "exp297" / name / "frames"


def pitch(name):
    return math.radians(16.9 if name in ("w1", "w2", "w3") else 19.)


def logged(name, walls):
    return walls.round(3) if name.startswith("w") else walls


def verify(name, r, mask):
    for key, bits in (("walls", SMALL | COLOUR), ("filled", SMALL | COLOUR | GREEN)):
        m = ((mask & bits) != 0).astype(np.uint8)
        rays = floor.eyes_video.sector_rays(m, floor.floor_seg.GAP, floor.live_brain.CAMERA_HEIGHT, pitch(name), 9)
        walls = logged(name, floor.live_brain.walls_of(rays, True))
        np.testing.assert_allclose(walls, r[key], rtol=0, atol=1e-9, err_msg=f"{name} {r['frame']} {key}")


def read(archive, name, r):
    buf = archive.read(f"{name}/{r['frame']}.png")
    m = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE)
    verify(name, r, m)
    return m


def main(runs):
    cv2.setNumThreads(1)
    inputs = json.loads((runs / "exp298/inputs.json").read_text())
    small, large = (floor.floor_seg.FloorSeg(size=n) for n in (256, 512))
    with ZipFile(runs / "exp299/masks.zip", "w") as archive:
        for name, log in inputs.items():
            eyes = floor.live_brain.Eyes(True, pitch=pitch(name), seg=ColourOnly())
            for r in log:
                if not r["frame_fresh"]:
                    continue
                frame, colour = eyes.floor(np.fromfile(frames(runs, name) / r["frame"], np.uint8))
                green = (lie_check.green_mask(frame) > 0).astype(np.uint8)
                m = SMALL * small.mask(frame) | COLOUR * colour | GREEN * green
                verify(name, r, m)
                m |= LARGE * large.mask(frame)
                ok, png = cv2.imencode(".png", m, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                if not ok:
                    raise ValueError(f"failed to encode {r['frame']}")
                archive.writestr(f"{name}/{r['frame']}.png", png.tobytes())
            print(name, eyes.count, "images", flush=True)
        if len(archive.namelist()) != 947:
            raise ValueError("expected 826 earlier and 121 paired frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    main(parser.parse_args().runs)
