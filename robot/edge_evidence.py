"""Exp299: localise lost obstacle evidence before timing warnings on the recorded steps."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from robot import approach_masks as masks, approach_risk as risk, floor_replay as floor, guard_report, mat_replay
from spider import forage2d

VIEWS = {"256c": masks.SMALL | masks.COLOUR, "256": masks.SMALL,
         "512c": masks.LARGE | masks.COLOUR, "512": masks.LARGE}
METHODS = ("camera", "echo", "both")
HEIGHT = 48


def measure(name, layers, view):
    m = ((layers & (VIEWS[view] | masks.GREEN)) != 0).astype(np.uint8)
    rays, winners, row, blind, distance = floor.eyes_video.sector_details(
        m, floor.floor_seg.GAP, floor.live_brain.CAMERA_HEIGHT, masks.pitch(name), 9)
    walls = masks.logged(name, floor.live_brain.walls_of(rays, True))
    sectors = []
    for j, (ray, win) in enumerate(zip(rays, winners, strict=True)):
        _, col, end, raw, bound, nothing = ray
        # A blind column starts on non-floor. Otherwise the first row above the last floor pixel is non-floor.
        bottom = row[win] - 1 + blind[win]
        ys = bottom - np.arange(HEIGHT)[:, None]
        if ys.min() < 0:
            raise ValueError("support extends past the top of the image")
        support = 1. - m[ys, np.arange(win.start, win.stop)].mean()
        kind = ("far" if nothing else "blind" if bound else "clipped" if raw <= forage2d.WALL_NEAR[j] else "edge")
        sectors.append(dict(ray=j, left=win.start, right=win.stop - 1, col=col, row=end, blind=int(blind[win].sum()),
                            kind=kind, raw=raw, wall=walls[j], support=support, veto=int(support < .75)))
    return m, distance, sectors


def patch(label, m, distance, sectors):
    lo, hi, y = (int(label[k]) for k in ("left", "right", "row"))
    near = distance < .9
    start, stop = np.flatnonzero(np.diff(np.r_[False, near, False])).reshape(-1, 2).T
    width = max((b - a for a, b in zip(start, stop) if a <= hi and b > lo), default=0)
    hits = [s for s in sectors if s["left"] <= hi and s["right"] >= lo and s["wall"] < .9]
    return dict(object=label["object"], left=lo, right=hi, row=y, foot=label["foot"],
                nonfloor=1. - m[y, lo:hi + 1].mean(), near=int(near[lo:hi + 1].sum()), width=width,
                rays=",".join(str(s["ray"]) for s in hits),
                supported=",".join(str(s["ray"]) for s in hits if not s["veto"]))


def replay(name, log, view, veto, action, *, direct=False, trace=False, quarters=4):
    """Keep lifetimes from the complete groups. Dropping a neighbour must not extend a return's life."""
    camera, echoes = [], []
    walked, last = 0., None
    for i, r in enumerate(log):
        if not r["frame_fresh"] or r["lie"]:
            camera, echoes, last = [], [], None
            continue
        if last is not None:
            walked += math.dist(last, r["pos"])
        last = r["pos"]
        t = r["time"]
        camera = [hit for hit in camera if t - hit.time <= hit.keep]
        echoes = [hit for hit in echoes if t - hit.time <= hit.keep]
        for hit in risk.readings(r, walked, view, direct=direct):
            if hit.source == "echo":
                echoes.append(hit)
            elif not veto or not r[view + "_veto"][int(hit.source[-1])]:
                camera.append(hit)
        previous = np.asarray(log[i - 1]["command"], float) if i else np.zeros(3)
        command = np.asarray(r["proposal"] if action == "proposal" else r["command"], float)
        step = dict(walk=name, view=view, veto=veto, action=action, time=t, frame=r["frame"],
                    forward=command[1], left=command[2])
        if trace:
            step["sources"] = {}
        for key, history in (("camera", camera), ("echo", echoes)):
            scores = step.get("sources") if key == "camera" else None
            count, source, when = risk.sweep(history, r, walked, previous, command, scores=scores, quarters=quarters)
            step[key + "_count"] = count
            step[key + "_source"] = source
            step[key + "_when"] = when
        step["both_count"] = max(step["camera_count"], step["echo_count"])
        for key in METHODS:
            step[key] = int(5 * step[key + "_count"] >= len(risk.SAMPLES))
        yield step


def extract(out, logs):
    labels = {}
    for label in guard_report.read(mat_replay.CAPTURES / "strips.tsv"):
        if label["left"]:
            labels.setdefault((label["walk"], float(label["time"])), []).append(label)
    sectors, patches = [], []
    with ZipFile(out / "masks.zip") as archive:
        for name, log in logs.items():
            for r in log:
                if not r["frame_fresh"]:
                    continue
                layers = masks.read(archive, name, r)
                for view in VIEWS:
                    m, d, rays = measure(name, layers, view)
                    r[view] = [s["wall"] for s in rays]
                    r[view + "_veto"] = [s["veto"] for s in rays]
                    key = dict(walk=name, time=r["time"], frame=r["frame"], view=view)
                    sectors.extend(dict(**key, **s) for s in rays)
                    for label in labels.get((name, r["time"]), []):
                        strip = patch(label, m, d, rays)
                        pixels = layers[strip["row"], strip["left"]:strip["right"] + 1]
                        net = VIEWS[view] & (masks.SMALL | masks.LARGE)
                        patches.append(dict(**key, **strip, net_floor=np.count_nonzero(pixels & net),
                                            colour=np.count_nonzero(pixels & masks.COLOUR),
                                            green=np.count_nonzero(pixels & masks.GREEN)))
            print(name, "measured", flush=True)
    if len(sectors) != 947 * 7 * len(VIEWS) or len(patches) != 25 * len(VIEWS):
        raise ValueError("incomplete comparison")
    mat_replay.write(out / "sectors.tsv", sectors)
    mat_replay.write(out / "patches.tsv", patches)


def remove_one(logs):
    """Post hoc: suppress only the suspect return, not every low-support return in the history."""
    for name, t, ray in (("w7", 50., 3), ("w3", 152., 5), ("a1", 2.01, 5)):
        for view in VIEWS:
            log = [dict(r, **{view + "_veto": [r["time"] == t and j == ray for j in range(forage2d.WALL_RAYS)]})
                   for r in logs[name]]
            before, after = (replay(name, log, view, veto, "sent") for veto in (0, 1))
            for a, b in zip(before, after, strict=True):
                if a["camera_count"] != b["camera_count"]:
                    yield dict(walk=name, view=view, removed=t, ray=ray, decision=a["time"],
                               original=a["camera_count"], without=b["camera_count"])


def score(runs, logs):
    events = {"w" + r["walk"]: r for r in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    original = guard_report.read(runs / "exp298/steps.tsv")
    steps, windows = [], []
    for view in VIEWS:
        for veto in (0, 1):
            check = []
            for name, log in logs.items():
                for action in ("sent", "proposal") if name.startswith("b") else ("sent",):
                    rows = list(replay(name, log, view, veto, action))
                    steps.extend(rows)
                    check.extend(rows)
                    for w in risk.windows(name, rows, events.get(name), METHODS):
                        windows.append(dict(view=view, veto=veto, **w))
            for step, ref in zip(check, original, strict=True):
                if any(str(step[k]) != ref[k] for k in ("walk", "action", "time", "frame")):
                    raise ValueError("unpaired decision")
                if view == "256c" and not veto and step["both_count"] != int(ref["sweep_green_count"]):
                    raise ValueError(f"unreproduced exp298 step {ref}")
            for key in ("camera", "both"):
                flagged = [w["walk"] for w in windows if w["view"] == view and w["veto"] == veto and
                           w["method"] == key and w["action"] == "sent" and not w["shift"] and w["flag"]]
                print(view, veto, key, *flagged)
    mat_replay.write(runs / "exp299/steps.tsv", steps)
    mat_replay.write(runs / "exp299/windows.tsv", windows)
    mat_replay.write(runs / "exp299/removed.tsv", list(remove_one(logs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    logs = json.loads((args.runs / "exp298/inputs.json").read_text())
    extract(args.runs / "exp299", logs)
    score(args.runs, logs)
