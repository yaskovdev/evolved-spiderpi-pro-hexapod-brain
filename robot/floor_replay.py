"""Exp288: read the same floor with thin rays and with sectors, before and after masking the mat."""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from robot import guard_replay, guard_report, lie_check, mat_detector, mat_replay
from spider import forage2d
from spider.landing import DISC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eyes_video  # noqa: E402
import floor_seg  # noqa: E402
import live_brain  # noqa: E402

VIEWS = ("logged", "thin", "sector", "disc", "green")
GUARDS = ("full", "long", "narrow", "outside")


def projection(shape, pitch, mats, radius=DISC + 0.02):
    mask = np.zeros(shape, np.uint8)
    angle = np.linspace(0., math.tau, 128, endpoint=False)
    for bearing, distance, _ in mats:
        x = distance * math.cos(bearing) + radius * np.cos(angle)
        y = distance * math.sin(bearing) + radius * np.sin(angle)
        u, v = mat_detector.ground_to_image(x, y, live_brain.CAMERA_HEIGHT, pitch)
        cv2.fillConvexPoly(mask, np.rint(np.column_stack((u, v))).astype(np.int32), 1)
    return mask


def masks(frame, floor, pitch, mats):
    disc = projection(floor.shape, pitch, mats)
    return {"sector": floor, "disc": floor | disc, "green": floor | (disc & lie_check.green_mask(frame))}


def ranges(mask, pitch, sector=9):
    rays = eyes_video.mask_rays(mask, floor_seg.GAP, live_brain.CAMERA_HEIGHT, pitch, sector)
    return np.round(live_brain.walls_of(rays, True), 3)


def conflict(mats, distance):
    hit = np.zeros(forage2d.WALL_RAYS, bool)
    half = forage2d.FIELD / (forage2d.WALL_RAYS - 1)
    for bearing, d, _ in mats:
        span = half + math.asin(min(1., DISC / d))
        hit |= (np.abs(forage2d.WALL_ANGLES - bearing) <= span) & (np.abs(distance - d) <= 0.15)
    return hit & (distance < forage2d.WALL_REACH)


def reconstruct(directory, model):
    seg = floor_seg.FloorSeg(model)
    rows = []
    for walk in range(1, 8):
        pitch = math.radians(16.9 if walk <= 3 else 19.)
        eyes = live_brain.Eyes(True, pitch=pitch, seg=seg)
        log = lie_check.log_of(walk)
        for i, r in enumerate(log):
            if not r["frame"] or not mat_replay.fresh_frame(r, log[i - 1] if i else {}):
                continue
            path = mat_replay.CAPTURES / f"frames{walk}" / r["frame"]
            frame, floor = eyes.floor(np.fromfile(path, np.uint8))
            mats = r["mats"]
            values = dict(logged=np.asarray(r["walls"]), thin=ranges(floor, pitch, 1), sector=ranges(floor, pitch))
            if mats:
                images = masks(frame, floor, pitch, mats)
                np.savez_compressed(directory / f"mask-{walk}-{i}.npz", **images)
                for name in ("disc", "green"):
                    values[name] = ranges(images[name], pitch)
            else:
                values["disc"] = values["green"] = values["sector"]
            conflicts = {k: conflict(mats, v) for k, v in values.items()}
            for j in range(forage2d.WALL_RAYS):
                rows.append(dict(walk=walk, index=i, time=r["time"], frame=r["frame"], ray=j, mats=len(mats),
                                 **{k: v[j] for k, v in values.items()},
                                 **{k + "_conflict": int(v[j]) for k, v in conflicts.items()}))
        sample = [x for x in rows if x["walk"] == walk]
        print(walk, eyes.count, "frames, mismatched thin rays", sum(x["logged"] != x["thin"] for x in sample))
    mat_replay.write(directory / "rays.tsv", rows)


def occlusion(pitch, distance, bearing):
    """An opaque strip in front of a projected disc, with a known segmentation before repair."""
    frame = np.full((480, 640, 3), (80, 110, 140), np.uint8)
    mats = [(bearing, distance, 1.)]
    disc = projection(frame.shape[:2], pitch, mats, DISC)
    frame[disc != 0] = (60, 150, 110)
    u, v = mat_detector.ground_to_image((distance - 0.10) * math.cos(bearing),
                                        (distance - 0.10) * math.sin(bearing), live_brain.CAMERA_HEIGHT, pitch)
    leg = np.ones_like(disc)
    leg[:round(v), round(u) - 8:round(u) + 8] = 0
    frame[leg == 0] = 25
    return frame, dict(leg=leg, **masks(frame, leg & (1 - disc), pitch, mats))


def controls():
    for p in (16.9, 19.):
        for d in (0.8, 1., 1.2):
            for b in (-12, 0, 12):
                pitch, bearing = math.radians(p), math.radians(b)
                _, images = occlusion(pitch, d, bearing)
                j = np.argmin(np.abs(forage2d.WALL_ANGLES - bearing))
                yield dict(pitch=p, distance=d, bearing=b, ray=j,
                           **{k: ranges(mask, pitch)[j] for k, mask in images.items()},
                           **{k + "_leg_pixels_lost": np.count_nonzero(images[k][images["leg"] == 0])
                              for k in ("disc", "green")})


def histories(rows):
    logs = {w: lie_check.log_of(w) for w in range(1, 8)}
    for view in VIEWS:
        for walk, log in logs.items():
            copy = list(log)
            frames = {}
            for row in rows:
                if int(row["walk"]) == walk:
                    rays = frames.setdefault(int(row["index"]), {})
                    rays[int(row["ray"])] = float(row[view])
            for i, rays in frames.items():
                copy[i] = dict(log[i], walls=[rays[j] for j in range(forage2d.WALL_RAYS)])
            for r in guard_replay.replay(walk, copy, GUARDS):
                yield dict(view=view, **r)


def report(directory):
    rows = guard_report.read(directory / "rays.tsv")
    count = len(rows)
    print("all thin", sum(r["thin"] == r["logged"] for r in rows), "/", count)
    # Exp263 landed between walks 5 and 6. Do not choose a detector by its agreement on each frame.
    calibration = []
    for walk in range(1, 8):
        sample = [r for r in rows if int(r["walk"]) == walk]
        original = "thin" if walk <= 5 else "sector"
        calibration.append(dict(walk=walk, original=original, count=len(sample),
                                **{k: sum(r[k] == r["logged"] for r in sample) for k in ("thin", "sector")}))
    mat_replay.write(directory / "calibration.tsv", calibration)
    matched = sum(r[r["original"]] for r in calibration)
    print("as recorded", matched, "/", count)
    if count != 826 * forage2d.WALL_RAYS or matched < 0.99 * count:
        raise ValueError("reconstruct the original camera before comparing sectors")
    for r in calibration:
        if not r["count"] or r[r["original"]] < 0.98 * r["count"]:
            raise ValueError(f"reconstruct walk {r['walk']} before comparing sectors")
    if any(r["mats"] == "0" and r[k] != r["sector"] for r in rows for k in ("disc", "green")):
        raise ValueError("mask changed a frame with no disc report")
    for k in VIEWS:
        print(k, "possible conflicts", sum(int(r[k + "_conflict"]) for r in rows),
              "changes from sectors", sum(r[k] != r["sector"] for r in rows))
    synthetic = list(controls())
    mat_replay.write(directory / "occlusion.tsv", synthetic)
    for k in ("sector", "disc", "green"):
        print(k, "leg within 2 cm", sum(abs(r["leg"] - r[k]) <= 0.020001 for r in synthetic), "/", len(synthetic))
    commands = list(histories(rows))
    mat_replay.write(directory / "commands.tsv", commands)
    groups = {v: {(r["walk"], r["time"]): r for r in commands if r["view"] == v} for v in VIEWS}
    logged = groups["logged"]
    keys = {k for k, r in logged.items() if r["blind"] or (k[0] == 4 and round(k[1]) == 109)}
    if len(keys) != 5 or len(logged) != 819:
        raise ValueError("unexpected reference history")
    summary = []
    for view, group in groups.items():
        if group.keys() != logged.keys():
            raise ValueError(f"unpaired decisions for {view}")
        other = set(group) - keys
        for guard in GUARDS:
            f, s = guard + "_forward", guard + "_side"
            if any(r["forward"] == r["side"] == 0. and (r[f] or r[s]) for r in group.values()):
                raise ValueError(f"{view} {guard} moved from a stationary command")
            row = dict(view=view, guard=guard, fast=sum(group[k][f] > 0.5 for k in keys),
                       changes=sum(group[k][guard + "_changed"] for k in other),
                       stops=sum(1 for k in other if group[k][f] == group[k][s] == 0.
                                 and (group[k]["forward"] != 0. or group[k]["side"] != 0.)),
                       different=sum(1 for k, r in group.items()
                                     if any(r[j] != groups["sector"][k][j] for j in (f, s))))
            summary.append(row)
            print(view, guard, *list(row.values())[2:])
    mat_replay.write(directory / "comparison.tsv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=floor_seg.MODEL)
    parser.add_argument("--report", action="store_true", help="reuse rays.tsv without running the image model")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.report:
        reconstruct(args.out, args.model)
    report(args.out)
