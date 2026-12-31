"""Exp369. Times of preview files relative to the last gait log entry, not camera exposures."""
import argparse
from pathlib import Path

import numpy as np

from robot import apartment, leg_trial, paired_report
from robot.echo_clock import HZ
from robot.mat_replay import write


def previews(events, end):
    lo, hi = apartment.PILOT.min(axis=0), apartment.PILOT.max(axis=0)
    previous = -np.inf
    for stamp, pos in events:
        if not previous < stamp:
            raise ValueError("out-of-order preview files")
        previous = stamp
        if pos is None:
            yield dict(to_end=end - stamp, fix="missing", x=None, y=None, heading=None, outside=None)
        else:
            x, y, heading = pos
            inside = np.all((lo < [x, y]) & ([x, y] < hi))
            yield dict(to_end=end - stamp, fix="outline" if heading is None else "tag",
                       x=x, y=y, heading=heading, outside=int(not inside))


def check(rows, reason, message):
    outside = [i for i, r in enumerate(rows) if r["outside"]]
    inside = [r for r in rows if r["outside"] == 0]
    last = rows[-1]
    if not inside or outside != ([len(rows) - 1] if reason == "edge" else []):
        raise ValueError("unmatched boundary trigger")
    if reason == "edge" and message != f"edge {last['x']:.1f},{last['y']:.1f}":
        raise ValueError("different edge coordinates")
    if reason == "lost" and (message != "lost tag" or last["fix"] != "missing"):
        raise ValueError("missing-track ending not recovered")
    dt = inside[-1]["to_end"]
    return dict(previews=len(rows), tags=sum(r["fix"] == "tag" for r in rows),
                outlines=sum(r["fix"] == "outline" for r in rows), last_inside_s=dt,
                low_s=dt - 1 / HZ, high_s=dt + 1 / HZ, last_preview_s=last["to_end"],
                gap_s=dt - last["to_end"], last_inside=inside[-1]["fix"], last_fix=last["fix"])


def report(directory, out):
    frames, summary = [], []
    for start in leg_trial.starts(directory):
        walk, reason = start["walk"], start["stop"]
        folder = directory / walk
        body, decisions = paired_report.decisions(folder)
        offset = np.median([r["wall"] - r["robot_clock"] for r in decisions])
        end = body["began"] + body["log"][-1][0] + offset
        items = list(previews(paired_report.events(folder / "watch.jsonl"), end))
        frames.extend(dict(walk=walk, **r) for r in items)
        summary.append(dict(walk=walk, stop=reason, **check(items, reason, (folder / "stop.txt").read_text().strip())))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "previews.tsv", frames)
    write(out / "watch.tsv", summary)
    for r in summary:
        print(r["walk"], r["stop"], *(round(r[k], 4) for k in ("last_inside_s", "last_preview_s", "gap_s")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
