"""Exp300: score the tape films, obstacle pixels and warning sources from the archived optical depths."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import maximum_filter

from robot import approach_depth as depth, approach_masks, approach_risk as risk, edge_evidence as edge
from robot import guard_report, mat_replay
from robot.approach_depth import U, V
from robot.floor_replay import live_brain
from robot.mat_detector import CLAWS, CX, CY, F
from spider import forage2d, world2d

HEIGHT = live_brain.CAMERA_HEIGHT
PITCH = math.radians(16.9)
VISIBLE = (V < CLAWS[0]) | (U < CLAWS[1]) | (U >= CLAWS[2])
CENTRE = (U >= 300) & (U < 340) & (V >= 160) & (V < 192)
ANCHORS = [(U >= a) & (U < a + 120) & (V >= 400) & (V < 448) for a in (40, 480)]
NEGATIVES = (("a1", 2.01, "parquet", 400, 479, 330), ("a2", 6., "parquet", 280, 359, 330),
             ("a1", 2.01, "mat", 220, 279, 334), ("a2", 2.01, "mat", 405, 464, 334))


def project(z, pitch):
    """Forward, left and down from the lens. Optical depth is not Euclidean range."""
    c, s = math.cos(pitch), math.sin(pitch)
    v = (V - CY) / F
    return z * (c - v * s), z * ((CX - U) / F), z * (s + v * c)


def scale_from_floor(down):
    patches = [down[region] for region in ANCHORS]
    left, right = (np.median(p) for p in patches)
    scale = HEIGHT / np.median(patches) if max(left, right) <= 1.2 * min(left, right) else np.nan
    return left, right, scale


def measure(x, y, down, scale):
    """Block centres carry the farthest distance in a fully supported 12 by 12 pixel footprint."""
    high = HEIGHT - down * scale
    valid = VISIBLE & (high >= .05) & (high <= .35)
    distances = np.where(valid, np.hypot(x, y) * scale, np.inf)
    blocks = maximum_filter(distances, size=3, mode="constant", cval=np.inf)
    sector = np.rint((np.arctan2(y, x) + forage2d.FIELD) / (2 * risk.HALF)).astype(int)
    sector = sector.clip(0, forage2d.WALL_RAYS - 1)
    winners = []
    for j in range(forage2d.WALL_RAYS):
        d = np.where(sector == j, blocks, np.inf)
        i = d.argmin()
        hit = np.isfinite(d.flat[i])
        winners.append(dict(ray=j, distance=d.flat[i], u=U.flat[i] if hit else None, v=V.flat[i] if hit else None,
                            height=high.flat[i] if hit else None))
    return high, blocks, winners


def views(z, pitch):
    x, y, down = project(z, pitch)
    left, right, fitted = scale_from_floor(down)
    for view, scale in (("raw", 1.), ("scaled", fitted)):
        meta = dict(view=view, left_down=left, right_down=right, scale=scale, usable=int(np.isfinite(scale)),
                    centre=np.median(x[CENTRE]) * scale)
        yield meta, measure(x, y, down, scale)


def controls(out, archive):
    records = guard_report.read(out / "images.tsv")
    rows = []
    for name in depth.CONTROLS:
        distance = 3.4 if name == "open" else float(name.split("-")[1])
        truth = distance + world2d.SONAR_X - forage2d.CAMERA_X
        frames = [r["frame"] for r in records if r["walk"] == name]
        if not frames or [int(f) for f in frames] != list(range(0, len(frames) * 4, 4)):
            raise ValueError(f"incomplete film {name}")
        for frame in frames:
            for meta, (_, _, rays) in views(depth.read(archive, name, frame), PITCH):
                middle = rays[3]["distance"]
                rows.append(dict(film=name, frame=frame, **meta, reference=truth, error=meta["centre"] - truth,
                                 middle=middle, near=int(middle < .9)))
        for view in ("raw", "scaled"):
            group = [r for r in rows if r["film"] == name and r["view"] == view]
            usable = [r["centre"] for r in group if r["usable"]]
            median = np.median(usable) if usable else np.nan
            print(f"{name:10s} {view:6s} {len(usable):2d}/{len(group)} centre {median:.3f} vs {truth:.3f},",
                  sum(r["near"] for r in group), "near")
    if len(rows) != 2 * 132:
        raise ValueError("incomplete tape controls")
    mat_replay.write(out / "controls.tsv", rows)


def marks():
    labels = {}
    for r in guard_report.read(mat_replay.CAPTURES / "strips.tsv"):
        if r["left"]:
            key = r["walk"], float(r["time"])
            labels.setdefault(key, []).append((r["object"], int(r["left"]), int(r["right"]), int(r["row"])))
    for name, time, obj, lo, hi, row in NEGATIVES:
        labels.setdefault((name, time), []).append((obj, lo, hi, row))
    return labels


def patch(label, high, blocks, winners):
    obj, lo, hi, row = label
    region = (U >= lo) & (U <= hi) & (V >= row - 64) & (V <= row) & VISIBLE
    heights = high[region]
    nearest = np.min(blocks[region], initial=np.inf)
    rays = [s["ray"] for s in winners if s["distance"] < .9 and lo <= s["u"] <= hi and row - 64 <= s["v"] <= row]
    return dict(object=obj, left=lo, right=hi, row=row, visible=region.sum(),
                height=np.median(heights) if heights.size else np.nan, nearest=nearest, near=int(nearest < .9),
                winners=",".join(map(str, rays)))


def extract(out, archive, logs):
    labels = marks()
    frames, sectors, patches = [], {}, []
    for name, log in logs.items():
        for r in log:
            if not r["frame_fresh"]:
                continue
            t = r["time"]
            z = depth.read(archive, name, r["frame"])
            for meta, (high, blocks, rays) in views(z, approach_masks.pitch(name)):
                view = meta["view"]
                key = dict(walk=name, time=t, frame=r["frame"])
                frames.append(dict(**key, **meta))
                key["view"] = view
                r[view] = np.array([s["distance"] for s in rays])
                r[view + "_usable"] = meta["usable"]
                for label in labels.get((name, t), []):
                    patches.append(dict(**key, usable=meta["usable"], **patch(label, high, blocks, rays)))
                for s in rays:
                    marked = [obj for obj, lo, hi, row in labels.get((name, t), [])
                              if s["u"] is not None and lo <= s["u"] <= hi and row - 64 <= s["v"] <= row]
                    sectors[name, t, view, s["ray"]] = dict(**key, **s, mark=",".join(marked))
            r["clipped"] = np.maximum(r["scaled"], forage2d.WALL_NEAR)
    if len(frames) != 947 * 2 or len(patches) != (25 + len(NEGATIVES)) * 2:
        raise ValueError("incomplete depth comparison")
    mat_replay.write(out / "frames.tsv", frames)
    mat_replay.write(out / "sectors.tsv", list(sectors.values()))
    mat_replay.write(out / "patches.tsv", patches)
    for view in ("raw", "scaled"):
        group = [r for r in patches if r["view"] == view]
        objects = [r for r in group if r["walk"].startswith("w")]
        floor = [r for r in group if not r["walk"].startswith("w")]
        print(view, "25 marks: visible and usable", sum(r["usable"] and bool(r["visible"]) for r in objects),
              "near", sum(r["near"] for r in objects), "won", sum(bool(r["winners"]) for r in objects),
              "floor controls: usable", sum(r["usable"] for r in floor), "near", sum(r["near"] for r in floor))
    return sectors


def score(runs, logs, sectors, *, experiment="exp300", views=("raw", "scaled", "clipped"), legs=("leg",)):
    events = {"w" + r["walk"]: r for r in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    baseline = guard_report.read(runs / "exp298/steps.tsv")
    steps, windows, sources = [], [], []
    for view in views:
        key = "scaled" if view == "clipped" else view
        paired = []
        for name, log in logs.items():
            usable = {r["time"]: r[key + "_usable"] for r in log if r["frame_fresh"]}
            for action in ("sent", "proposal") if name.startswith("b") else ("sent",):
                rows = list(edge.replay(name, log, view, 0, action, direct=view != "clipped", trace=True))
                for step in rows:
                    t = step["time"]
                    step["usable"] = usable[t]
                    step["leg_count"] = 0
                    for (when, source), count in step.pop("sources").items():
                        hit = sectors[name, when, key, int(source[-1])]
                        if hit["mark"] in legs:
                            step["leg_count"] = max(step["leg_count"], count)
                        best = step["camera_when"] == when and step["camera_source"] == source
                        sources.append(dict(walk=name, view=view, action=action, time=t, when=when, source=source,
                                            u=hit["u"], v=hit["v"], distance=hit["distance"], mark=hit["mark"],
                                            count=count, best=int(best)))
                    step["leg"] = int(5 * step["leg_count"] >= len(risk.SAMPLES))
                paired.extend(rows)
                for w in risk.windows(name, rows, events.get(name), (*edge.METHODS, "leg")):
                    windows.append(dict(view=view, **w))
        for step, ref in zip(paired, baseline, strict=True):
            if any(str(step[k]) != ref[k] for k in ("walk", "time", "action", "frame", "forward", "left")):
                raise ValueError(f"unpaired decision: {step}")
            if not (step["forward"] or step["left"]) and step["both_count"]:
                raise ValueError(f"stationary warning: {step}")
        steps.extend(paired)
        sent = [w for w in windows if w["view"] == view and w["action"] == "sent"]
        clear = {w["walk"] for w in sent if w["evidence"] == "no contact seen"}
        moving = [r for r in paired if r["walk"] in clear and r["action"] == "sent" and (r["forward"] or r["left"])]
        print(view, "usable on clear steps", sum(s["usable"] for s in moving), "/", len(moving))
        for method in (*edge.METHODS, "leg"):
            flags = [w for w in sent if w["method"] == method and w["flag"]]
            counts = [sum(w["evidence"] == "push" and w["shift"] == shift for w in flags) for shift in risk.SHIFTS]
            print(method, "pushes", counts, "clear steps", sum(s[method] for s in moving),
                  "nominal flags", *(w["walk"] for w in flags if not w["shift"]))
    out = runs / experiment
    mat_replay.write(out / "steps.tsv", steps)
    mat_replay.write(out / "windows.tsv", windows)
    mat_replay.write(out / "sources.tsv", sources)


def main(runs):
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    out = runs / "exp300"
    with ZipFile(out / "depth.zip") as archive:
        controls(out, archive)
        sectors = extract(out, archive, logs)
    score(runs, logs, sectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    main(parser.parse_args().runs)
