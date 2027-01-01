"""Exp297. Reproduce the camera, then ask what changed a single step, never the subsequent walk."""
import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


def images(folder, log, seg):
    from robot import floor_replay as floor, lie_check, mat_detector
    from spider import forage2d

    live = floor.live_brain
    pitch = math.radians(live.CAMERA_PITCH)
    eyes = live.Eyes(True, pitch=pitch, seg=seg)
    for r in log:
        frame, mask = eyes.floor(np.fromfile(folder / "frames" / r["frame"], np.uint8))
        rays = floor.eyes_video.mask_rays(mask, eyes.learned.gap, eyes.h, pitch, 9)
        walls = live.walls_of(rays, True)
        np.testing.assert_array_equal(walls.round(3), r["walls"])
        found = mat_detector.detect(frame, eyes.h, live.CAMERA_PITCH)
        mats = [] if found is None else [[round(found[0], 4), round(found[1], 3), round(found[2], 2)]]
        if mats != r["mats"] or r["seen"] != (found is not None and forage2d.in_mat_sight(*found[:2])):
            raise ValueError(f"unreproduced mat in {folder.name} {r['frame']}")
        green = lie_check.green_mask(frame)
        hit = np.array([bool(green[v, u]) for _, u, v, *_ in rays]) & forage2d.wall_bound(walls, True)
        # A diagnostic only: even a fragment too close for the range detector can interrupt a floor ray.
        filled = live.walls_of(floor.eyes_video.mask_rays(mask | (green > 0), eyes.learned.gap, eyes.h, pitch, 9), True)
        yield dict(frame=r["frame"], walls=walls.tolist(), found=found, green=hit.tolist(), filled=filled.tolist())


def odometry(log, start, *, elapsed=False):
    """Reintegrate, never choose the pose by agreement with the teacher. The old log rounded pos to mm."""
    from robot.floor_replay import live_brain

    pose = live_brain.Pose()
    command = np.zeros(3)
    sent = 0.
    for r in log:
        now = r["wall"] - start
        if not sent < now < r["sent_time"] or r["lie"] or not r["frame_fresh"]:
            raise ValueError("expected an uninterrupted awake approach")
        pose.walked(command, pose.heading, r["heading"], now - sent, elapsed=elapsed)
        yield dict(r, pos=pose.pos.copy())
        sent = r["sent_time"]
        # The body was still walking the old command while the brain was deciding.
        pose.walked(command, pose.heading, r["sent_heading"], sent - now, elapsed=elapsed)
        command = np.array(r["command"])


def observation(r):
    from robot.floor_replay import live_brain as live

    if r["lying"] or r["dark_mat"] != -1 or r["overheated"]:
        raise ValueError("expected an awake single approach to a lit mat")
    b, d = r["found"][:2] if r["seen"] else (0., 0.)
    angle = r["heading"] + b
    normal = -np.array([[math.cos(angle), math.sin(angle)]]) if r["seen"] else np.zeros((1, 2))
    data = {k: np.array([r[k]]) for k in ("heading", "pos", "seen", "which", "reading", "walls", "battery",
                                         "overheated", "frame_age", "frame_fresh", "sonar_fresh", "stalled")}
    return dict(**data, time=r["time"], bearing=np.array([b]), distance=np.array([d]), normal=normal,
                temperature=np.array([live.forage2d.sensed(r["temperature"], "guess")]),
                alive=np.ones(1, bool), asleep=np.zeros(1), docked=np.zeros(1, bool), charging=np.zeros(1, bool),
                vanishes=False, dock_out=0., walls_near=True, mat_which=np.array([-1]),
                mat_seen=np.zeros(1, bool), mat_bearing=np.zeros(1), mat_distance=np.zeros(1))


def compare(folder, log, brain):
    from robot.guard_replay import replay

    # Applying the guard to an already guarded command cannot tell what it changed.
    proposals, errors = [], []
    for i, r in enumerate(log):
        if i:
            brain.previous[0] = log[i - 1]["command"]
        decided = brain(observation(r))[0]
        proposals.append(brain.taught[0, :3].copy())
        errors.append(float(np.max(np.abs(decided[:4] - r["decided"][:4]))))

    def check(indices):
        rows = [dict(r, walls=r["filled"]) if i in indices else r for i, r in enumerate(log)]
        return list(replay(folder.name, rows, ("narrow",), proposals=proposals))

    def motion(step):
        return step["narrow_forward"], step["narrow_side"]

    original = check(())
    changed = [i for i, r in enumerate(log) if r["walls"] != r["filled"]]
    diagnostic = check(changed)
    alone = {i: check((i,)) for i in changed}
    for i, (a, b) in enumerate(zip(original, diagnostic, strict=True)):
        r = log[i]
        checked, filled = motion(a), motion(b)
        error = max(errors[i], float(np.max(np.abs(np.subtract(checked, r["command"][1:])))))
        if a["frame"] != r["frame"] or not error < .01:
            raise ValueError(f"unreproduced step in {folder.name} {r['frame']}: {error}")
        sources = [str(j + 1) for j in alone if motion(alone[j][i]) != checked]
        yield dict(walk=folder.name, time=r["time"], seen=int(r["seen"]), echo=r["reading"],
                   green=sum(r["green"]), error=error, forward=a["forward"], side=a["side"],
                   sent_f=r["command"][1], sent_s=r["command"][2], changed=a["narrow_changed"],
                   filled_f=filled[0], filled_s=filled[1], different=int(checked != filled),
                   source_frames=",".join(sources))


def audit(folder, body, log, make_brain):
    # The two decision timestamps were rounded to 1 and 10 ms. Sweep their common possible start.
    offsets = [r["wall"] - r["time"] for r in log]
    lo, hi = max(offsets) - .0055, min(offsets) + .0055
    if lo > hi:
        raise ValueError("inconsistent clocks")
    samples = [list(compare(folder, list(odometry(log, start)), make_brain())) for start in np.linspace(lo, hi, 11)]
    steps = samples[len(samples) // 2]
    ticks = np.array([body["began"] + tick[0] for tick in body["log"]])
    commands = np.array([tick[5] for tick in body["log"]])
    for i, (step, r) in enumerate(zip(steps, log, strict=True)):
        contrasts = {(s[i]["changed"], s[i]["different"], s[i]["source_frames"]) for s in samples}
        if len(contrasts) != 1:
            raise ValueError(f"clock-sensitive contrast in {folder.name} at {step['time']}")
        step["max_error"] = max(s[i]["error"] for s in samples)
        end = log[i + 1]["robot_clock"] if i + 1 < len(log) else np.inf
        match = np.all(np.abs(commands - r["command"]) < .0006, axis=1)
        step["matched_ticks"] = np.count_nonzero(match & (ticks >= r["robot_clock"]) & (ticks < end))
        if not step["matched_ticks"]:
            raise ValueError(f"no gait sample in {folder.name} at {step['time']}")
    return steps


def main(directory, measured=False):
    # Geometry, the memory and the camera read their configuration at import.
    settings = json.loads((directory / "b1/settings.json").read_text())
    for key in list(os.environ):
        if key.startswith("SPIDER_"):
            del os.environ[key]
    os.environ.update({k: v for k, v in settings["env"].items() if k.startswith("SPIDER_")})
    os.environ["SPIDER_MAT_SLAM"] = "6,0.10,0.008,2,0.15"
    from spider import configure_numba_cache

    configure_numba_cache()
    from robot import floor_replay, mat_replay, paired_report
    from spider import planner2d

    cv2.setNumThreads(1)
    path = "gaits/exp93-memory.npz"
    args = argparse.Namespace(**floor_replay.live_brain.world_of(path, settings["flags"]))
    model, params = planner2d.Model(args.model), np.load(path)["params"][None]
    seg = None if measured else floor_replay.floor_seg.FloorSeg()
    checks, frames = [], []
    for folder in paired_report.approaches(directory):
        body, log = paired_report.decisions(folder)
        path = folder / "ranges.jsonl"
        if not measured:
            records = list(images(folder, log, seg))
            path.write_text("".join(json.dumps(r, default=lambda v: v.item()) + "\n" for r in records))
        rows = []
        for r, record in zip(log, paired_report.events(path), strict=True):
            if r["frame"] != record["frame"] or not np.array_equal(np.round(record["walls"], 3), r["walls"]):
                raise ValueError(f"wrong ranges in {folder.name} for {r['frame']}")
            rows.append(dict(r, **record))
        for r in rows:
            for j, d in enumerate(r["walls"]):
                frames.append(dict(walk=folder.name, time=r["time"], sector=j, seen=int(r["seen"]),
                                   logged=round(d, 3), green=int(r["green"][j]), filled=round(r["filled"][j], 3)))
        if folder.name.startswith("b"):
            if json.loads((folder / "settings.json").read_text()) != settings:
                raise ValueError(f"different settings in {folder}")
            steps = audit(folder, body, rows, lambda: planner2d.reflex_of(model, params, 1, args, teach=True))
            print(folder.name, len(steps), "max error", round(max(r["max_error"] for r in steps), 4),
                  "changed", sum(r["changed"] for r in steps), "different", sum(r["different"] for r in steps))
            checks.extend(steps)
    mat_replay.write(directory / "sectors.tsv", frames)
    mat_replay.write(directory / "steps.tsv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measured", action="store_true", help="use archived ranges instead of private camera frames")
    args = parser.parse_args()
    main(args.directory, args.measured)
