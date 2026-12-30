"""Exp333. Extract just the rim masks at independent phone fixes. No room images in the release."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from robot import paired_report, room_check, settle_trial
from robot.mat_replay import write

SHIFTS = (0., -.10, .10)
HEIGHTS = (np.inf, 1.8)


def fixes(track, decisions):
    good = np.flatnonzero(track[:, 1] == 1)
    for i, r in enumerate(decisions):
        for shift in SHIFTS:
            target = r["wall"] - shift
            k = good[np.argmin(abs(track[good, 0] - target))] if len(good) else None
            dt = track[k, 0] - target if k is not None else None
            yield i, shift, k if dt is not None and abs(dt) <= .20 else None, dt


def masks(folder, track, centre, indices):
    start = float((folder / "room.start").read_text().split("start ")[1].split()[0])
    u, v = np.rint(centre).astype(int)
    w = paired_report.RIM + paired_report.TRAVEL
    frames = {}
    cap = cv2.VideoCapture(str(folder / "room.mov"))
    try:
        for k in sorted(indices):
            while cap.grab():
                t = start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if t < track[k, 0] - .00051:
                    continue
                ok, frame = cap.retrieve()
                if not ok or abs(t - track[k, 0]) > .00051:
                    raise ValueError(f"no matching frame for {folder.name} fix {k}")
                frames[str(k)] = room_check.green_pixels(frame)[v-w:v+w, u-w:u+w]
                break
            else:
                raise ValueError(f"video ended before {folder.name} fix {k}")
    finally:
        cap.release()
    return frames


def references(folder, out, measured):
    _, log = paired_report.decisions(folder)
    track, disc, scale = paired_report.track(folder)
    pixel = np.array([scale, -scale])
    first, _ = paired_report.rims(folder, disc / pixel, True)
    pairs = list(fixes(track, log))
    indices = {k for _, _, k, _ in pairs if k is not None}
    path = out / f"{folder.name}-rims.npz"
    if not measured:
        np.savez_compressed(path, **masks(folder, track, disc / pixel, indices))
    positions = {}
    with np.load(path) as saved:
        if set(saved.files) != set(map(str, indices)):
            raise ValueError(f"changed clock matches on {folder.name}")
        for k in indices:
            try:
                shift, support = paired_report.rim_shift(first, saved[str(k)])
            except ValueError:
                continue
            positions[k] = disc + shift * pixel, support
    for i, shift, k, dt in pairs:
        for height in HEIGHTS:
            row = dict(walk=folder.name, index=i, time=log[i]["time"], shift=shift, height=height,
                       fix=k, dt=dt, support=None, x=None, y=None, yaw=None, disc_x=None, disc_y=None)
            if k in positions:
                xy, support = positions[k]
                x, y, yaw = settle_trial.projected(track[k, 2:5], scale, height, .16)
                row.update(support=support, x=x, y=y, yaw=yaw, disc_x=xy[0], disc_y=xy[1])
            yield row


def main(directory, out, measured):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in paired_report.approaches(directory):
        records = list(references(folder, out, measured))
        rows.extend(records)
        nominal = [r for r in records if not r["shift"] and np.isinf(r["height"])]
        print(folder.name, len(nominal), "decisions,", sum(r["x"] is not None for r in nominal), "references",
              flush=True)
    write(out / "reference.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="use released binary rim masks")
    args = parser.parse_args()
    main(args.directory, args.out, args.measured)
