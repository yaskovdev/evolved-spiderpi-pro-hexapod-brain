#!/usr/bin/env python3
"""
robot/mat_detector.py over a directory of frames (JPEGs, as live_brain.py --frames saves them) or films (camera_probe.py
film's npz): per frame, the mat found (distance m, bearing deg + left, score) or "-", and a summary; with labels, the
frames' truth, so false mats can be counted.

    python robot/mat_eval.py DIR|FILM.npz [...] [--labels LABELS.json] [--green 10|none] [--h 0.39] [--pitch 16.9]
        [--hits]

LABELS.json maps a frame's name (a JPEG's file name, or FILM.npz:INDEX) to null (no mat in sight) or [distance m,
bearing deg] (the mat's centre from the camera); frames not in it are counted apart. A detection within TOLERANCE of
the truth is a true one, any other a false one. --hits prints only the frames where a mat was found.
"""
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mat_detector  # noqa: E402

TOLERANCE = (0.3, 10.0)  # share of the distance, degrees of bearing


def frames(paths):
    """(name, BGR frame) of each JPEG in the directories and each frame of the films, in order."""
    for path in paths:
        if os.path.isdir(path):
            for jpeg in sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.jpeg"))):
                yield os.path.basename(jpeg), cv2.imread(jpeg, cv2.IMREAD_COLOR)
        elif path.endswith(".npz"):
            for k, frame in enumerate(mat_detector.frames_of(path)):
                yield f"{os.path.basename(path)}:{k}", frame
        else:
            yield os.path.basename(path), cv2.imread(path, cv2.IMREAD_COLOR)


def verdict(found, truth):
    """'true', 'false' or 'miss' (or '' when right: none found where there is none) of a detection against a label."""
    if found is None:
        return "miss" if truth is not None else ""
    if truth is None:
        return "false"
    distance, bearing = truth
    near = abs(found[1] / distance - 1) <= TOLERANCE[0] and abs(math.degrees(found[0]) - bearing) <= TOLERANCE[1]
    return "true" if near else "false"


def evaluate(named, labels=None, green=mat_detector.GREEN, h=0.39, pitch=16.9, hits=False, out=sys.stdout):
    """Prints a line a frame and the summary; returns the counts."""
    labels = labels or {}
    counts = dict(frames=0, found=0, labelled=0, empty=0, true=0, false=0, miss=0, unreadable=0)
    for name, frame in named:
        if frame is None:
            counts["unreadable"] += 1
            print(f"{name}  unreadable", file=out)
            continue
        counts["frames"] += 1
        found = mat_detector.detect(frame, h, pitch, green=green)
        counts["found"] += found is not None
        mark = ""
        if name in labels:
            counts["labelled"] += 1
            counts["empty"] += labels[name] is None
            mark = verdict(found, labels[name])
            if mark:
                counts[mark] += 1
        if found is not None or not hits:
            text = f"{found[1]:5.2f} m {math.degrees(found[0]):+6.1f} deg score {found[2]:5.1f}" if found else "-"
            print(f"{name}  {text}  {mark}".rstrip(), file=out)
    print(f"\n{counts['frames']} frames, a mat found in {counts['found']}"
          f" ({100 * counts['found'] / max(counts['frames'], 1):.1f} %)", file=out)
    if counts["labelled"]:
        print(f"labelled {counts['labelled']} ({counts['empty']} with no mat): {counts['true']} true, "
              f"{counts['false']} false, {counts['miss']} missed", file=out)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--labels")
    parser.add_argument("--green", default=str(mat_detector.GREEN), help="detect's green, or none for any colour")
    parser.add_argument("--h", type=float, default=0.39)
    parser.add_argument("--pitch", type=float, default=16.9)
    parser.add_argument("--hits", action="store_true")
    args = parser.parse_args()
    labels = json.load(open(args.labels)) if args.labels else None
    green = None if args.green.lower() == "none" else float(args.green)
    evaluate(frames(args.paths), labels, green, args.h, args.pitch, args.hits)


if __name__ == "__main__":
    main()
