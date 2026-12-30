"""Exp298: verify both camera histories and export only the inputs to the step checks."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from robot import floor_replay as floor, guard_report, lie_check, mat_replay, paired_replay, paired_report
from spider import forage2d


def earlier(directory, seg):
    rays = iter(guard_report.read(directory / "rays.tsv"))
    for w in range(1, 8):
        pitch = math.radians(16.9 if w <= 3 else 19.)
        eyes = floor.live_brain.Eyes(True, pitch=pitch, seg=seg)
        log = lie_check.log_of(w)
        for i, r in enumerate(log):
            if not r["frame"] or not mat_replay.fresh_frame(r, log[i - 1] if i else {}):
                continue
            path = mat_replay.CAPTURES / f"frames{w}" / r["frame"]
            frame, mask = eyes.floor(np.fromfile(path, np.uint8))
            raw = floor.ranges(mask, pitch)
            recorded = floor.ranges(mask, pitch, 1) if w <= 5 else raw
            np.testing.assert_array_equal(recorded, r["walls"])
            for j, d in enumerate(raw):
                ref = next(rays)
                if (int(ref["walk"]), int(ref["index"]), ref["frame"], int(ref["ray"]), float(ref["sector"])) != (
                        w, i, r["frame"], j, d):
                    raise ValueError(f"unreproduced exp288 sector in walk {w}, {r['frame']}, {j}")
            r["walls"] = raw.tolist()
            r["filled"] = floor.ranges(mask | (lie_check.green_mask(frame) > 0), pitch).tolist()
        yield f"w{w}", log
    if next(rays, None) is not None:
        raise ValueError("unmatched exp288 rows")


def paired(directory, seg):
    steps = iter(guard_report.read(directory / "steps.tsv"))
    for folder in paired_report.approaches(directory):
        _, log = paired_report.decisions(folder)
        guarded = folder.name.startswith("b")
        if guarded:
            offsets = [r["wall"] - r["time"] for r in log]
            log = list(paired_replay.odometry(log, (max(offsets) + min(offsets)) / 2))
        archived = paired_report.events(folder / "ranges.jsonl")
        for r, image, ref in zip(log, paired_replay.images(folder, log, seg), archived, strict=True):
            if image["frame"] != ref["frame"]:
                raise ValueError(f"wrong frame in {folder}")
            for key in ("walls", "filled"):
                np.testing.assert_allclose(image[key], ref[key], rtol=0., atol=1e-9)
                r[key] = ref[key]
            if guarded:
                step = next(steps)
                if step["walk"] != folder.name or float(step["time"]) != r["time"]:
                    raise ValueError(f"wrong proposal in {folder}")
                # Narrow changed only translation. The turn was logged to three decimal places.
                r["proposal"] = [r["command"][0], float(step["forward"]), float(step["side"])]
                r["changed"] = int(step["changed"])
        yield folder.name, log
    if next(steps, None) is not None:
        raise ValueError("unmatched exp297 steps")


def inputs(log):
    for i, r in enumerate(log):
        old = log[i - 1] if i else {}
        row = {k: r[k] for k in ("time", "command", "frame", "lie")}
        row["frame_fresh"] = "filled" in r
        if row["frame_fresh"]:
            row.update({k: r[k] for k in ("reading", "heading", "frame_age", "stalled", "walls", "filled")})
            row["pos"] = np.asarray(r["pos"]).tolist()
            row["sonar_fresh"] = r.get("sonar_fresh", r["reading"] != old.get("reading"))
            if "proposal" in r:
                row.update(proposal=r["proposal"], changed=r["changed"])
        yield row


def main(runs):
    cv2.setNumThreads(1)
    seg = floor.floor_seg.FloorSeg()
    out = runs / "exp298"
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for generator, source, count in ((earlier, "exp288", 826), (paired, "exp297", 121)):
        group = {name: list(inputs(log)) for name, log in generator(runs / source, seg)}
        n = sum(r["frame_fresh"] for log in group.values() for r in log)
        if n != count:
            raise ValueError(f"expected {count} fresh frames for {source}, got {n}")
        print(source, n, "frames,", n * forage2d.WALL_RAYS, "sectors reproduced", flush=True)
        data.update(group)
    (out / "inputs.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    main(parser.parse_args().runs)
