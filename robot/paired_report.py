"""Exp297. Score the two ends of a return from independent tracks, not the virtual charger."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from robot.mat_replay import write
from robot.room_check import green_pixels
from spider.landing import overlap

ORDER = ("ab", "ba", "ba", "ab", "ba", "ab")
RIM, TRAVEL = 75, 100  # pixels at the session's scale of about 2 mm per pixel


def approaches(directory):
    for pair, order in enumerate(ORDER, 1):
        for arm in order:
            yield directory / f"{arm}{pair}"


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def decisions(folder):
    body = json.loads((folder / "body/body-walk-1.json").read_text())
    log = events(folder / "walk.jsonl")
    # The Pi may still have answered the client while lowering the body after a local stop.
    end = body["began"] + body["log"][-1][0]
    if body["stop"]:
        log = [r for r in log if r["robot_clock"] <= end]
    return body, log


def rims(folder, centre, measured):
    files = [folder / f"rim-{part}.png" for part in ("start", "end")]
    if measured:
        return [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in files]
    cap = cv2.VideoCapture(str(folder / "room.mov"))
    try:
        ok, first = cap.read()
        if not ok:
            raise ValueError(folder)
        # The phone's variable frame rate makes CAP_PROP_FRAME_COUNT an overestimate.
        last = None
        while cap.grab():
            _, last = cap.retrieve()
    finally:
        cap.release()
    if last is None:
        raise ValueError(f"missing resting frame for {folder}")
    u, v = np.rint(centre).astype(int)
    w = RIM + TRAVEL
    masks = [green_pixels(frame)[v-w:v+w, u-w:u+w] for frame in (first, last)]
    for file, mask in zip(files, masks):
        if mask.shape != (2 * w, 2 * w) or not cv2.imwrite(str(file), mask):
            raise ValueError(f"cannot save disc region for {folder}")
    return masks


def rim_shift(first, last):
    """Match the initial disc silhouette to the exposed rim, not edges inside the occluding body."""
    a = first[TRAVEL:-TRAVEL, TRAVEL:-TRAVEL]
    kernel = np.ones((3, 3), np.uint8)
    rim = a - cv2.erode(a, kernel)
    edges = last - cv2.erode(last, kernel)
    if not rim.any() or not edges.any():
        raise ValueError("missing disc rim")
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    # Vote within three pixels of each rim point. A foot can hide the mat but cannot add green outside it.
    votes = cv2.matchTemplate(np.maximum(3 - distance, 0), rim.astype(np.float32), cv2.TM_CCORR)
    x, y = cv2.minMaxLoc(votes)[3]
    inside = distance[y:y + len(a), x:x + len(a)][rim != 0]
    support = float(np.mean(inside < 3))
    if support < 0.15 or x in (0, 2 * TRAVEL) or y in (0, 2 * TRAVEL):
        raise ValueError("check the exposed rim by hand")
    return np.array([x - TRAVEL, y - TRAVEL]), support


def signed_cm(pose, disc):
    theta = math.radians(pose[2])
    c, s = math.cos(theta), math.sin(theta)
    return 100 * overlap((disc - pose[:2]) @ np.array([[c, -s], [s, c]]))


def track(folder):
    with (folder / "track.csv").open() as f:
        head = f.readline().split()
        rows = np.loadtxt(f, delimiter=",", skiprows=1)
    return rows, np.array(head[2:4], float), float(head[5])


def score(folder, measured=False):
    body, log = decisions(folder)
    tr, disc, scale = track(folder)
    t = log[0]["wall"]
    found = tr[tr[:, 1] == 1]
    early = found[(found[:, 0] >= t - .5) & (found[:, 0] <= t + .2)]
    if not len(early):
        raise ValueError(f"no initial fix for {folder}")
    start = np.median(early[:, 2:], axis=0)
    late = found[found[:, 0] >= tr[-1, 0] - .5]
    px = np.array([scale, -scale])
    shift, support = rim_shift(*rims(folder, disc / px, measured))
    end = disc + shift * px
    delta = disc - start[:2]
    reason = (folder / "stop.txt").read_text().split()
    rest = log[-1]["lie"] and log[-1]["decided"][3] > 0 and not log[-1]["overheated"]
    stop = body["stop"] or (reason[0] if reason else "rest" if rest else "timeout")
    result = dict(walk=folder.name, dx=delta[0], dy=delta[1], heading=start[2],
                  seconds=body["log"][-1][0], decisions=len(log), seen=sum(r["seen"] for r in log), stop=stop,
                  disc_x=end[0], disc_y=end[1], moved_cm=100 * np.linalg.norm(end - disc), support=support,
                  last_fix_age=tr[-1, 0] - found[-1, 0], rest_x=None, rest_y=None, rest_deg=None, overlap_cm=None,
                  requested_overlap=0 if stop != "rest" else None)
    if len(late):
        pose = np.median(late[:, 2:], axis=0)
        result.update(rest_x=pose[0], rest_y=pose[1], rest_deg=pose[2], overlap_cm=signed_cm(pose, end))
        if stop == "rest":
            result["requested_overlap"] = int(result["overlap_cm"] > 0)
    return result


def report(directory, measured=False):
    rows = [score(p, measured) for p in approaches(directory)]
    pairs = []
    for i in range(0, len(rows), 2):
        a, b = rows[i:i + 2]
        d = math.hypot(a["dx"] - b["dx"], a["dy"] - b["dy"])
        yaw = abs(math.remainder(a["heading"] - b["heading"], 360))
        pairs.append(dict(first=a["walk"], second=b["walk"], cm=100 * d, degrees=yaw,
                          within=int(d <= .10 and yaw <= 10)))
    write(directory / "approaches.tsv", rows)
    write(directory / "pairs.tsv", pairs)
    for r in rows:
        print(r["walk"], r["stop"], "rim", round(r["support"], 2), "shift cm", round(r["moved_cm"], 1),
              "overlap cm", round(r["overlap_cm"], 1) if r["overlap_cm"] is not None else "inspect film")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measured", action="store_true", help="use archived disc masks instead of private video")
    args = parser.parse_args()
    report(args.directory, args.measured)
