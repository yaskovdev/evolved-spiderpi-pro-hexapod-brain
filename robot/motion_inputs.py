"""Exp309. Extract reset tracks from the local phone recordings. Publish only relative clocks and measurements."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from robot import echo_clock, overhead_track

SCALE, CLOCK = .001934, -.010


def body_track(tags):
    """Tag pixels to body metres. Use the standing offset of exp297, not the position of the arm."""
    t, _, x, y, heading = tags[tags[:, 1] == 1].T
    h = np.radians(heading)
    return np.column_stack((t, x * SCALE + .0145 * np.cos(h) + .1004 * np.sin(h),
                            -y * SCALE + .0145 * np.sin(h) - .1004 * np.cos(h), heading - 81.60))


def inputs(body, track):
    log = body["log"]
    if any(row[3] is None for row in log):
        raise ValueError("missing gyro sample")
    spin = np.array([row[3][5] - body["gyro_bias"][2] for row in log]) / echo_clock.SCALE
    return dict(track=track, command=np.array([row[5] for row in log]), demand=np.array([row[2] for row in log]),
                yaw_rate=spin)


def extract(folder, out):
    body = json.loads((folder / "body/body-walk-1.json").read_text())
    first = float((folder / "room.start").read_text().split("start ")[1].split()[0])
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "tag.csv"
        subprocess.run([sys.executable, overhead_track.__file__, folder / "room.mov",
                        str(first - body["began"] - CLOCK), csv, "id=2", "every=2"], check=True)
        tags = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
    if not len(tags) or not np.all(np.diff(tags[:, 0]) > 0.):
        raise ValueError(f"missing or unordered video timestamps on {folder.name}")
    track = body_track(tags)
    if len(track):
        track[:, 1:3] -= track[0, 1:3]
    np.savez_compressed(out / f"{folder.name}.npz", **inputs(body, track))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for directory in sorted(args.directory.glob("reset*")):
        print(directory.name, flush=True)
        extract(directory, args.out)
