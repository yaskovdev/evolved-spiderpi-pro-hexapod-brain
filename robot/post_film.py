"""Exp301: compare uprights, candidate feet and the retained readings on the same onboard view."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot import approach_masks, guard_report, mat_replay, post_contrast as post, post_evidence as evidence
from robot.edge_film import YELLOW
from robot.local_film import FAINT, FONT, INK, RED
from spider.show import save_gif


def picture(frame, labels, masks=None, rays=()):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image, "RGBA")
    if masks is None:
        for a in labels:
            x, y, row = (int(a[k]) for k in ("left", "right", "row"))
            draw.line((x, row, y, row), fill=YELLOW, width=5)
            if a["foot"] == "visible":
                u, v = int(a["foot_u"]), int(a["foot_v"])
                draw.line((u - 12, v, u + 12, v), fill="white", width=4)
                draw.line((u, v - 12, u, v + 12), fill="white", width=4)
    else:
        for mask, colour, length in ((masks[1], (0, 198, 240, 55), 48), (masks[2], (255, 118, 30, 210), 4)):
            for i, j in zip(*np.nonzero(mask.any(axis=0))):
                u, v = post.COLUMNS[j], post.BOTTOMS[i]
                draw.line((u, v - length, u, v), fill=colour, width=4)
        for a in rays:
            u, v = int(a["u"]), int(a["v"])
            draw.circle((u, v), 9, outline="black", width=6)
            draw.circle((u, v), 9, outline="white", width=3, fill="white" if float(a["distance"]) < .9 else None)
    return image.resize((320, 240))


def panel(archive, frame, name, key, title, labels, sectors, steps=None):
    canvas = Image.new("RGB", (996, 407), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), title, font=FONT, fill=INK)
    for i, (view, caption) in enumerate((("hand", "Marks by eye"), ("grey", "Darker than both sides"),
                                         ("depth", "Nearer than both sides"))):
        x = 6 + i * 332
        draw.rectangle((x, 29, x + 319, 350), fill=FAINT)
        draw.text((x + 6, 34), caption, font=FONT, fill=INK)
        rays = sectors.get((name, key, view), [])
        masks = None if view == "hand" else evidence.read(archive, name, key, view)
        canvas.paste(picture(frame, labels, masks, rays), (x, 55))
        if i == 0:
            text = ", ".join(a["object"] + ": " + a["foot"] for a in labels) or "No mark in this test"
        else:
            near = [float(a["distance"]) for a in rays if float(a["distance"]) < .9]
            text = f"{len(near)} near sectors"
            if near:
                text += f"    |    Nearest {min(near):.2f} m"
        draw.text((x + 5, 302), text, font=FONT, fill=INK)
        if steps is not None:
            r = steps[name, key, view]
            text = f"Step: {r['camera_count']}/256"
            if r["camera_source"]:
                text += f"    from {r['camera_when']} s, #{r['camera_source'][-1]}"
            draw.text((x + 5, 326), text, font=FONT, fill=RED if int(r["camera"]) else INK)
        else:
            draw.text((x + 5, 326), "Before the walk. No step scored.", font=FONT, fill=INK)
    draw.text((10, 357), "Yellow: annotated strip. Cross: estimated foot. Blue: upright. Orange: candidate bottom. "
              "Circles: nearest per sector, filled under 90 cm.", font=FONT, fill=INK)
    line = ("Left step uses only the ten supplied feet on walks 5 and 7. No sonar. Red at 52 conflicts. "
            "The original commands still run." if steps is not None else
            "27 December. Four starts facing chairs, then four free. A marked upright need not be the one touched.")
    draw.text((10, 381), line, font=FONT, fill=INK)
    return canvas


def main(runs, out):
    data = runs / "exp301"
    starts = guard_report.read(evidence.OLDER / "starts.tsv")
    labels = evidence.labels(starts)
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    gaps = {"w" + a["walk"]: float(a["gap_video"]) - float(a["lag"])
            for a in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    steps = {(r["walk"], r["frame"], r["view"]): r for r in guard_report.read(data / "steps.tsv")
             if r["action"] == "sent"}
    sectors = {}
    for a in guard_report.read(data / "sectors.tsv"):
        sectors.setdefault((a["walk"], a["frame"], a["view"]), []).append(a)
    with ZipFile(data / "contrast.zip") as archive:
        images = []
        for a in starts:
            name, key = a["walk"], a["frame"]
            jpeg, t = evidence.start_image(a)
            frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            # Only display the test area on the old starts. Measurements used the whole picture.
            frame[:195] = 55
            if name in ("chair-1", "chair-2", "chair-3", "open-1", "open-3"):
                frame[:, 480:] = 55
            if name == "chair-1":
                frame[:278, :182] = 55
            title = f"{name}    |    Frame {key}, {t:.3f} s    |    Grey: parts of photograph hidden for display"
            images.append(panel(archive, frame, name, key, title, labels.get((name, key), []), sectors))
        save_gif(images, out / "exp301-starts.gif", .5)
        for name in ("w5", "w7", "a1", "a2"):
            images = []
            for r in logs[name]:
                t, key = r["time"], r["frame"]
                if (name, key, "grey") not in steps:
                    continue
                title = f"{name.upper()}    |    {t:.2f} s"
                if name in gaps:
                    dt = gaps[name] - t
                    if not -1.4 <= dt <= 4.8:
                        continue
                    title += f"    |    {abs(dt):.2f} s {'before' if dt > 0 else 'after'} last gap"
                    title += "    |    In window" if .5 <= dt <= 3 else "    |    Outside window"
                else:
                    title += "    |    No contact seen on the way to the mat"
                title += "    |    Moving" if any(r["command"][1:]) else "    |    No translation"
                frame = cv2.imread(str(approach_masks.frames(runs, name) / key))
                images.append(panel(archive, frame, name, key, title, labels.get((name, t), []), sectors, steps))
            save_gif(images, out / f"exp301-{name}.gif", .5 if name.startswith("w") else 2 / 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.runs, args.out)
