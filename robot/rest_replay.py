"""Exp304. First possible extra stop on each recorded A walk. Score only after deciding."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from robot import belief_trial


def requests(directory, make):
    from robot import paired_replay
    from robot.floor_replay import live_brain
    from spider.belief_rest import options

    speeds = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
    for folder, log, inputs, lo, hi in belief_trial.recordings(directory):
        for clock, start in enumerate(np.linspace(lo, hi, 11)):
            teacher, first, worst = make(1), {}, 0.
            last = None
            for j, r in enumerate(paired_replay.odometry(inputs, start)):
                if j:
                    teacher.previous[0] = log[j - 1]["command"]
                previous = teacher.previous.copy()
                proposal = teacher(paired_replay.observation(r))
                worst = max(worst, np.max(np.abs(proposal[0, :4] - r["decided"][:4])))
                if log[j]["lie"]:
                    continue
                decision = options(teacher.memory, previous, np.array([r["command"]]), np.ones(1, bool), speeds)
                last = (j, r["time"], decision["gap"][0], decision["now"][0], decision["next_step"][0])
                for rule in ("wide", "choice"):
                    if decision[rule][0] and rule not in first:
                        first[rule] = last
            if not worst < .01:
                raise ValueError(f"unreproduced decision on {folder.name}")
            for rule in ("wide", "choice"):
                keys = ("index", "time", "gap", "now", "next_step")
                yield dict(walk=folder.name, rule=rule, clock=clock, error=worst, original=int(log[-1]["lie"]),
                           extra=int(rule in first), **dict(zip(keys, first.get(rule, last), strict=True)))


def mask_at(folder, when, centre):
    from robot import paired_report, room_check

    start = float((folder / "room.start").read_text().split("start ")[1].split()[0])
    cap = cv2.VideoCapture(str(folder / "room.mov"))
    try:
        while cap.grab():
            t = start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t < when - .00051:
                continue
            ok, frame = cap.retrieve()
            if not ok or abs(t - when) > .00051:
                break
            u, v = np.rint(centre).astype(int)
            w = paired_report.RIM + paired_report.TRAVEL
            return room_check.green_pixels(frame)[v-w:v+w, u-w:u+w]
    finally:
        cap.release()
    raise ValueError(f"no matching video frame on {folder.name}")


def compare(folder, index, out, measured):
    from robot import paired_report

    result = dict(fix_s=None, support=None, shift_cm=None, distance_cm=None, overlap_cm=None)
    t = paired_report.decisions(folder)[1][index]["wall"]
    track, disc, scale = paired_report.track(folder)
    good = track[track[:, 1] == 1]
    fix = good[np.argmin(abs(good[:, 0] - t))]
    result["fix_s"] = fix[0] - t
    if abs(result["fix_s"]) > .20:
        return result
    px = np.array([scale, -scale])
    path = out / f"{folder.name}-{index}-rim.png"
    if measured:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"missing mask {path}")
    else:
        mask = mask_at(folder, fix[0], disc / px)
        if not cv2.imwrite(str(path), mask):
            raise ValueError(f"cannot save {path}")
    first = cv2.imread(str(folder / "rim-start.png"), cv2.IMREAD_GRAYSCALE)
    try:
        shift, support = paired_report.rim_shift(first, mask)
    except ValueError:
        return result
    result.update(support=support, shift_cm=100 * np.linalg.norm(shift * px),
                  distance_cm=100 * np.linalg.norm(fix[2:4] - disc - shift * px),
                  overlap_cm=paired_report.signed_cm(fix[2:], disc + shift * px))
    return result


def main(directory, out, measured):
    make = belief_trial.stock(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    rows = list(requests(directory, make))
    fixes = {}
    for row in rows:
        key = row["walk"], row["index"]
        if key not in fixes:
            fixes[key] = compare(directory / key[0], key[1], out, measured)
        row.update(fixes[key])
        if row["clock"] == 5:
            print(row["walk"], row["rule"], row["extra"], row["time"], row["now"], row["next_step"],
                  row["distance_cm"], row["overlap_cm"])
    write(out / "recorded.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="read the masks instead of private room films")
    args = parser.parse_args()
    main(args.directory, args.out, args.measured)
