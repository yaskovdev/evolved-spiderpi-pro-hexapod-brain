"""spider.plate_sight in an arena's own tags (a process of its own: the map's size is fixed when spider is imported)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHECK = """
import json, math
import numpy as np
from spider import forage2d, plate_sight, world2d
_, tags, normals = forage2d.world([2000118], 4, True)
tag, normal = tags[0, 0], normals[0, 0]
eye = tag + 0.8 * normal
toward = math.atan2(-normal[1], -normal[0])
heading = np.array([toward, toward + math.pi, toward])
pos = eye - forage2d.CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], 1)
dark = np.zeros((3, 4), bool)
dark[2, 0] = True
read, nearest, echo, ranges, floor, _, _ = plate_sight.sight(2000118, pos, heading, dark)
print(json.dumps(dict(read=read[:, 0].tolist(), echo=echo[:, 0].tolist(), nearest=float(nearest[0]),
                      range=float(ranges[0, 0]), sonar_to_wall=0.8 + forage2d.CAMERA_X - world2d.SONAR_X)))
"""


def test_a_tag_is_read_facing_it_lit_and_its_wall_echoes():
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json")
    done = subprocess.run([sys.executable, "-c", CHECK], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    # Facing it lit, facing away, facing it dark: the camera reads it only the first time.
    assert got["read"] == [True, False, False]
    assert got["echo"] == [True, False, True]
    assert abs(got["nearest"] - 0.8) < 1e-6
    # The sonar sits SONAR_X ahead of the centre, the camera CAMERA_X: the wall is straight ahead of both.
    assert abs(got["range"] - got["sonar_to_wall"]) < 0.02
