"""Exp300: compare raw and floor-scaled height on the tape films and original moving views."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot import approach_depth as depth, approach_masks, guard_report, height_evidence as height, mat_replay
from robot.edge_film import TITLES, YELLOW
from robot.local_film import FAINT, FONT, INK, RED
from spider.show import save_gif


def picture(frame, labels, data=None, control=False, sources=()):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if data is not None:
        high, blocks, rays = data
        colour = np.zeros((*high.shape, 3), np.uint8)
        colour[np.isfinite(blocks)] = (0, 166, 222)
        colour[blocks < .9] = (255, 86, 22)
        colour[~height.VISIBLE] = (45, 53, 65)
        colour = cv2.resize(colour, (640, 480), interpolation=cv2.INTER_NEAREST)
        rgb = np.where(colour.any(axis=2, keepdims=True), .27 * rgb + .73 * colour, .82 * rgb).astype(np.uint8)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    if data is None:
        for region in height.ANCHORS:
            x, y = depth.U[region], depth.V[region]
            draw.rectangle((x.min() - 2, y.min() - 2, x.max() + 1, y.max() + 1), outline="#00ffa9", width=3)
    if control:
        draw.rectangle((300, 160, 339, 191), outline=YELLOW, width=3)
    for _, lo, hi, row in labels:
        draw.rectangle((lo, row - 64, hi, row), outline=YELLOW, width=2)
        draw.line((lo, row, hi, row), fill=YELLOW, width=6)
    if data is not None:
        for hit in rays:
            if hit["distance"] < .9:
                x, y = int(hit["u"]), int(hit["v"])
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="white", outline="black", width=3)
    for x, y in sources:
        draw.ellipse((x - 15, y - 15, x + 15, y + 15), outline="black", width=10)
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline="#ff55cb", width=6)
    return image.resize((320, 240))


def panel(frame, labels, z, pitch, title, info, steps=None, sources=()):
    image = Image.new("RGB", (996, 410), "white")
    draw = ImageDraw.Draw(image)
    draw.text((9, 6), title, fill=INK, font=FONT)
    for i, caption in enumerate(("Onboard camera", "Metric depth", "Scaled to the floor")):
        x = 6 + i * 332
        draw.rectangle((x, 30, x + 319, 353), fill=FAINT)
        draw.text((x + 6, 35), caption, fill=INK, font=FONT)
    image.paste(picture(frame, labels, control=steps is None, sources=sources), (6, 57))
    draw.text((12, 304), info, fill=INK, font=FONT)
    label = "Yellow: centre" if steps is None else "Yellow: search"
    label += "    |    Green: scale patches"
    draw.text((12, 328), label, fill=INK, font=FONT)
    for i, (meta, data) in enumerate(height.views(z, pitch), 1):
        x = 6 + i * 332
        image.paste(picture(frame, labels, data, steps is None, sources if i == 2 else ()), (x, 57))
        near = [s for s in data[2] if s["distance"] < .9]
        reading = f"Scale {meta['scale']:.2f}    |    {len(near)} near sectors"
        if not meta["usable"]:
            reading = "No scale: unknown"
        draw.text((x + 6, 304), reading, fill=INK, font=FONT)
        if steps is None:
            text = f"Centre: {meta['centre']:.2f} m" if meta["usable"] else "Centre withheld"
            warning = data[2][3]["distance"] < .9
            if warning:
                text += "    |    Near in sector 3"
        else:
            step = steps[meta["view"]]
            warning = int(step["camera"])
            text = f"Camera: {step['camera_count']}/256"
            if step["camera_source"]:
                text += f"    from {step['camera_when']} s, #{step['camera_source'][-1]}"
        draw.text((x + 6, 328), text, fill=RED if warning else INK, font=FONT)
    draw.text((9, 362), "Supported at 5-35 cm above floor: orange under 90 cm, blue farther. "
              "White dots: nearest close block in each sector.", fill=INK, font=FONT)
    legend = ("Yellow box: forward distance, not necessarily the taped surface. Sectors #6 to #0 from left to right."
              if steps is None else "Red text: 52+ conflicts. Pink rings: sources of scaled warnings in the "
              "scored window, including later steps. Camera only.")
    draw.text((9, 385), legend, fill=INK, font=FONT)
    return image


def controls(data, archive):
    rows = guard_report.read(data / "controls.tsv")
    images = []
    for name in depth.CONTROLS:
        group = [r for r in rows if r["film"] == name and r["view"] == "raw"]
        r = group[len(group) // 2]
        index = int(r["frame"])
        with np.load(depth.RANGES / (name + ".npz"), allow_pickle=True) as film:
            frame = cv2.imdecode(film["frames"][index], cv2.IMREAD_COLOR)
        if name.startswith("box"):
            frame = cv2.GaussianBlur(frame, (51, 51), 12)
        z = depth.read(archive, name, r["frame"])
        title = f"19 December    |    {name}    |    Frame {index}    |    One frame, not the film median"
        reference = "Box by sonar" if name.startswith("box") else "Wall by tape" if name != "open" else "Open ahead"
        info = f"{reference}, from lens: {float(r['reference']):.3f} m"
        images.append(panel(frame, [], z, height.PITCH, title, info))
    return images


def main(runs, out):
    data = runs / "exp300"
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    gaps = {"w" + s["walk"]: float(s["gap_video"]) - float(s["lag"])
            for s in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    labels = height.marks()
    steps = {(r["walk"], float(r["time"]), r["view"]): r for r in guard_report.read(data / "steps.tsv")
             if r["action"] == "sent"}
    sources = {}
    for s in guard_report.read(data / "sources.tsv"):
        name, t = s["walk"], float(s["time"])
        if s["view"] != "scaled" or s["action"] != "sent" or int(s["count"]) < 52:
            continue
        if name not in gaps or .5 <= gaps[name] - t <= 3:
            sources.setdefault((name, float(s["when"])), set()).add((int(s["u"]), int(s["v"])))
    with ZipFile(data / "depth.zip") as archive:
        save_gif(controls(data, archive), out / "exp300-controls.gif", .5)
        for name, title in TITLES.items():
            images = []
            for r in logs[name]:
                t, gap = r["time"], gaps.get(name)
                if r["lie"] or not r["frame_fresh"] or (gap is not None and not 0 <= gap - t <= 4.9):
                    continue
                frame = cv2.imread(str(approach_masks.frames(runs, name) / r["frame"]))
                if name == "w3":
                    frame = cv2.GaussianBlur(frame, (51, 51), 12)
                z = depth.read(archive, name, r["frame"])
                heading = f"{name.upper()}    {title}    |    Decision at {t:.2f} s"
                info = "Moving" if any(r["command"][1:]) else "No translation"
                if gap is not None:
                    heading += f"    |    {gap - t:.2f} s before last gap"
                    info += ", in time window" if .5 <= gap - t <= 3 else ", outside time window"
                current = {v: steps[name, t, v] for v in ("raw", "scaled")}
                images.append(panel(frame, labels.get((name, t), []), z, approach_masks.pitch(name),
                                    heading, info, current, sorted(sources.get((name, t), ()))))
            save_gif(images, out / f"exp300-{name}.gif", .5 if name.startswith("w") else 2 / 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.runs, args.out)
