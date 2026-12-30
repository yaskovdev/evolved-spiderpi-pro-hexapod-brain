"""Exp301: archive the two scans and score their endpoints on the frozen histories."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from robot import approach_depth as depth, approach_masks, guard_report, height_evidence as height
from robot import mat_replay, post_contrast as post
from spider import forage2d

OLDER = mat_replay.CAPTURES.parent / "stall-20261227"
LEGS = ("leg", "chair-left", "chair-right")


def labels(starts):
    marks = {}
    for a in starts:
        if a["left"]:
            marks[a["walk"], a["frame"]] = [dict(a, object="leg")]
    feet = {(a["walk"], a["time"], a["object"]): a for a in guard_report.read(mat_replay.CAPTURES / "feet.tsv")}
    for a in guard_report.read(mat_replay.CAPTURES / "strips.tsv"):
        if a["object"] in LEGS:
            a.update(feet.pop((a["walk"], a["time"], a["object"])))
            marks.setdefault((a["walk"], float(a["time"])), []).append(a)
    for name, t, obj, lo, hi, row in height.NEGATIVES:
        marks.setdefault((name, t), []).append(dict(object=obj, left=lo, right=hi, row=row,
                                                    foot="control", foot_u="", foot_v=""))
    if feet or sum(map(len, marks.values())) != 18:
        raise ValueError("incomplete upright or control labels")
    return marks


def start_image(a):
    with np.load(OLDER / (a["walk"] + ".npz"), allow_pickle=True) as data:
        t = data["times"] - json.loads(str(data["meta"]))["start"]
        i = np.flatnonzero(t <= 0)[-1]
        if str(i) != a["frame"]:
            raise ValueError(f"wrong pre-command frame for {a['walk']}")
        return data["frames"][i], t[i]


def frames(logs, starts):
    for a in starts:
        yield a["walk"], a["frame"], a["frame"], height.PITCH
    for name, log in logs.items():
        for r in log:
            if r["frame_fresh"]:
                yield name, r["time"], r["frame"], approach_masks.pitch(name)


def measure(runs, logs, starts, marks):
    out = runs / "exp301"
    net = depth.Indoor(runs / "exp300/indoor.onnx")
    expected = {(a["walk"], a["frame"]): a["jpeg_sha256"]
                for a in guard_report.read(runs / "exp300/images.tsv")}
    old = {a["walk"]: a for a in starts}
    pictures, probes = [], []
    with (ZipFile(runs / "exp300/depth.zip") as depths,
          ZipFile(out / "contrast.zip", "w", ZIP_DEFLATED) as archive):
        for name, key, frame, _ in frames(logs, starts):
            if name in old:
                jpeg, t = start_image(old[name])
            else:
                jpeg, t = np.fromfile(approach_masks.frames(runs, name) / frame, np.uint8), key
            digest = hashlib.sha256(jpeg).hexdigest()
            if name not in old and digest != expected[name, frame]:
                raise ValueError(f"image differs from exp300: {name}/{frame}")
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            z = net.measure(image) / 1000 if name in old else depth.read(depths, name, frame)
            pictures.append(dict(walk=name, frame=frame, time=t, jpeg_sha256=digest))
            for view, field in (("grey", post.grey(image)), ("depth", z)):
                scores, feet = post.scan(field, view)
                masks = np.stack((np.isfinite(scores), scores >= post.CUT[view], feet))
                archive.writestr(f"{name}/{frame}.{view}", np.packbits(masks).tobytes())
                if (name, key) in marks:
                    fixed = post.band(field, 20, view)
                    for a in marks[name, key]:
                        i = round((int(a["row"]) - 8) / 4)
                        u = (int(a["left"]) + int(a["right"])) / 2
                        j = np.argmin(abs(post.COLUMNS - u))
                        probes.append(dict(walk=name, frame=frame, view=view, object=a["object"],
                                           u=post.COLUMNS[j], v=4 * i + 8, contrast=fixed[i, j]))
    if len(pictures) != 955 or len(probes) != 36:
        raise ValueError("incomplete measurement")
    mat_replay.write(out / "images.tsv", pictures)
    mat_replay.write(out / "probes.tsv", probes)


def read(archive, name, frame, view):
    buf = archive.read(f"{name}/{frame}.{view}")
    bits = np.unpackbits(np.frombuffer(buf, np.uint8))
    return bits.reshape(3, len(post.WIDTHS), len(post.BOTTOMS), len(post.COLUMNS)).astype(bool)


def matches(a, u, v):
    inside = (int(a["left"]) <= u) & (u <= int(a["right"]))
    if a["foot"] == "visible":
        return inside & (abs(u - int(a["foot_u"])) <= 16) & (abs(v - int(a["foot_v"])) <= 16)
    return inside & (v >= int(a["row"]))


def source(a, s, view):
    if view == "hand":
        # The foot of a sloping post can be outside the strip marked higher up.
        return (s["u"], s["v"]) == (int(a["foot_u"]), int(a["foot_v"]))
    return matches(a, s["u"], s["v"])


def patch(a, masks, rays):
    valid, uprights, feet = masks
    lo, hi, row = (int(a[k]) for k in ("left", "right", "row"))
    cols = (lo <= post.COLUMNS) & (post.COLUMNS <= hi)
    band = (row < post.BOTTOMS) & (post.BOTTOMS <= row + 48)
    strip = cols & band[:, None]
    u, v, _ = post.coordinates(feet)
    hits = [str(s["ray"]) for s in rays if matches(a, s["u"], s["v"])]
    return dict(object=a["object"], left=lo, right=hi, row=row, foot=a["foot"], foot_u=a["foot_u"],
                foot_v=a["foot_v"], room=int(valid[:, strip].any()), upright=int(uprights[:, strip].any()),
                endpoints=np.count_nonzero(matches(a, u, v)), winners=",".join(hits))


def extract(out, logs, starts, marks):
    steps = {(name, r["time"]): r for name, log in logs.items() for r in log if r["frame_fresh"]}
    sectors, patches, counts = {}, [], []
    with ZipFile(out / "contrast.zip") as archive:
        for name, key, frame, pitch in frames(logs, starts):
            step = steps.get((name, key))
            labels_here = marks.get((name, key), [])
            visible = [a for a in labels_here if a["foot"] == "visible"]
            for view in (*post.CUT, "hand"):
                info = dict(walk=name, frame=frame, view=view)
                if view == "hand":
                    u = np.array([int(a["foot_u"]) for a in visible])
                    v = np.array([int(a["foot_v"]) for a in visible])
                    widths = np.zeros(len(u), int)
                else:
                    masks = read(archive, name, frame, view)
                    u, v, widths = post.coordinates(masks[2])
                rays = list(post.nearest(u, v, widths, pitch))
                if view != "hand":
                    patches.extend(dict(**info, **patch(a, masks, rays)) for a in labels_here)
                counts.append(dict(**info, endpoints=len(u), sectors=len(rays),
                                   near=sum(int(s["distance"] < .9) for s in rays)))
                walls = np.full(forage2d.WALL_RAYS, np.inf)
                for s in rays:
                    walls[s["ray"]] = s["distance"]
                    matched = [a["object"] for a in visible if source(a, s, view)]
                    sectors[name, key, view, s["ray"]] = dict(**info, **s, mark=",".join(matched))
                if step is not None:
                    step[view] = walls
                    step[view + "_usable"] = int(view != "hand" or bool(visible))
    if len(counts) != 955 * 3 or len(patches) != 36:
        raise ValueError("incomplete archived scans")
    mat_replay.write(out / "frames.tsv", counts)
    mat_replay.write(out / "patches.tsv", patches)
    mat_replay.write(out / "sectors.tsv", list(sectors.values()))
    return sectors


def main(runs, measure_first=False):
    out = runs / "exp301"
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    starts = guard_report.read(OLDER / "starts.tsv")
    marks = labels(starts)
    if measure_first:
        out.mkdir(parents=True, exist_ok=True)
        measure(runs, logs, starts, marks)
    sectors = extract(out, logs, starts, marks)
    height.score(runs, logs, sectors, experiment="exp301", views=(*post.CUT, "hand"), legs=LEGS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--measure", action="store_true", help="rebuild the scans from the original images")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    main(args.runs, args.measure)
