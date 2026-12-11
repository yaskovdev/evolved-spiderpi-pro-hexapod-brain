"""
Puts the overhead camera's film of a walk (robot/overhead_rec.swift, .mov) next to what the robot saw (robot/robot_cam.py,
.avi with every frame's time in .json) as a GIF, in sync. The .avi's frame rate is nominal (it says 30, the camera gives
about 12.5) and the overhead film starts some time after its recorder, so the overhead film's start on the robot's clock
is found by matching the motion seen by both cameras (the robot turning, standing up).

    python robot/side_by_side.py OVERHEAD.mov ROBOT.avi ROBOT.json OUT.gif [crop=w:h:x:y] [start end (s of overhead)]
"""
import glob
import json
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

FPS = 8
LEFT = (480, 270)
RIGHT = (360, 270)


def frames(video, folder, filters):
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", filters, "-vsync", "0", f"{folder}/%05d.png"],
                   check=True)
    return sorted(glob.glob(f"{folder}/*.png"))


def times(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of",
                          "csv=p=0", video], check=True, capture_output=True, text=True).stdout
    return np.array(sorted(float(x) for x in out.split() if x.strip()))


def motion(paths, rows=None):
    f = np.array([np.asarray(Image.open(p).convert("L").resize((160, 90)), float)[:rows] for p in paths])
    return np.abs(np.diff(f, axis=0)).mean((1, 2))


def start(robot_times, robot_motion, overhead_times, overhead_motion):
    """The overhead film's first frame on the robot's clock: where the two cameras' motion correlates best."""
    grid = np.arange(robot_times[1], robot_times[-1], 0.05)
    seen = np.interp(grid, robot_times[1:], robot_motion)
    best = (-2.0, 0.0)
    for t0 in np.arange(robot_times[0] - 10, robot_times[0] + 10, 0.02):
        o = np.interp(grid - t0, overhead_times[1:], overhead_motion, left=np.nan, right=np.nan)
        m = ~np.isnan(o)
        if m.sum() > 100:
            best = max(best, (np.corrcoef(seen[m], o[m])[0, 1], t0))
    return best


def main(overhead, robot, robot_json, out, crop=None, first=None, last=None):
    robot_times = np.array(json.load(open(robot_json))["times"])
    with tempfile.TemporaryDirectory() as tmp:
        left = frames(overhead, f"{tmp}", (f"crop={crop}," if crop else "") + f"scale={LEFT[0]}:{LEFT[1]}")
        subprocess.run(["mkdir", f"{tmp}/r", f"{tmp}/o"], check=True)
        right = frames(robot, f"{tmp}/r", f"scale={RIGHT[0]}:{RIGHT[1]}")
        overhead_times = times(overhead)[:len(left)]
        r, t0 = start(robot_times, motion(right, 40), overhead_times, motion(left))
        print(f"overhead film starts at {t0:.2f} on the robot's clock (correlation {r:.2f})")
        seen = robot_times - t0
        first = float(first) if first else max(0.0, seen[0])
        last = float(last) if last else min(overhead_times[-1], seen[-1])
        for k, t in enumerate(np.arange(first, last, 1 / FPS)):
            frame = Image.new("RGB", (LEFT[0] + RIGHT[0], LEFT[1]))
            frame.paste(Image.open(left[np.searchsorted(overhead_times, t)]), (0, 0))
            frame.paste(Image.open(right[max(0, np.searchsorted(seen, t, "right") - 1)]), (LEFT[0], 0))
            frame.save(f"{tmp}/o/{k:05d}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/o/%05d.png", "-vf",
                        "split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];"
                        "[b][p]paletteuse=dither=none:diff_mode=rectangle", out], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
