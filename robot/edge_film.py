"""Exp299: show the source photograph, winning pixel windows and delayed camera warnings."""
import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot import approach_masks as masks, edge_evidence as edge, guard_report, mat_replay
from robot.local_film import FAINT, FONT, INK, RED

YELLOW = "#ffe838"
TITLES = {"w7": "Chair and wheel", "w5": "Chairs", "w6": "Wheel", "w3": "Box",
          "a1": "Clean landing A1", "a2": "Clean landing A2"}


def picture(frame, labels, mask=None, sectors=()):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if mask is not None:
        floor = mask != 0
        rgb[floor] = .45 * rgb[floor] + np.array([0, 86, 114])
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for s in sectors:
        if s["wall"] < .9:
            colour = "#ff5933" if not s["veto"] else "#ffffff"
            draw.rectangle((s["left"], s["row"] - edge.HEIGHT, s["right"], s["row"]), outline=colour, width=3)
    for r in labels:
        if r["left"]:
            y = int(r["row"])
            marker = (int(r["left"]) - 1, y, int(r["right"]) + 1, y)
            draw.line(marker, fill="black", width=10)
            draw.line(marker, fill=YELLOW, width=6)
    return image.resize((320, 240))


def panel(name, r, gap, frame, layers, labels, steps):
    time = r["time"]
    if name == "w3":
        frame = cv2.GaussianBlur(frame, (51, 51), 12)  # Obscure shipping labels after scoring.
    image = Image.new("RGB", (996, 411), "white")
    draw = ImageDraw.Draw(image)
    title = f"{name.upper()}    {TITLES[name]}    |    Decision at {time:.2f} s"
    if gap is not None:
        lead = gap - time
        title += f"    |    {lead:.2f} s before last gap    |    "
        title += "Eligible" if .5 <= lead <= 3 and any(r["command"][1:]) else "Outside window or stationary"
    draw.text((9, 6), title, fill=INK, font=FONT)
    for i, (view, label) in enumerate(((None, "Original camera view"), ("256c", "256 + colour fill"),
                                       ("512", "512 without colour fill"))):
        x = 6 + i * 332
        draw.rectangle((x, 30, x + 319, 355), fill=FAINT)
        draw.text((x + 6, 35), label, fill=INK, font=FONT)
        if not view:
            image.paste(picture(frame, labels), (x, 57))
            draw.text((x + 5, 303), "Yellow: manually marked furniture" if labels else "Recorded approach",
                      fill=INK, font=FONT)
            draw.text((x + 5, 328), "Camera alone. No steering changes.", fill=INK, font=FONT)
            continue
        m, _, sectors = edge.measure(name, layers, view)
        image.paste(picture(frame, labels, m, sectors), (x, 57))
        for veto, method in enumerate(("All", "Supported")):
            s = steps[name, time, view, veto]
            count = int(s["camera_count"])
            text = f"{method}: {count}/256"
            if count:
                text += f"  from {s['camera_when']} s, #{s['camera_source'][-1]}"
            draw.text((x + 5, 303 + veto * 25), text, fill=RED if int(s["camera"]) else INK, font=FONT)
    draw.text((9, 363), "Blue: floor including green    |    Near windows: red if supported, white if rejected"
              "    |    Sectors #6 to #0 from left to right", font=FONT, fill=INK)
    draw.text((9, 385), "Counts: conflicts out of 256, not probabilities. Red text: warning (52 or more)."
              " The reading can come from an earlier image.", font=FONT, fill=INK)
    return image


def main(runs, out):
    data = runs / "exp299"
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    gaps = {"w" + s["walk"]: float(s["gap_video"]) - float(s["lag"])
            for s in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    labels = guard_report.read(mat_replay.CAPTURES / "strips.tsv")
    steps = {(r["walk"], float(r["time"]), r["view"], int(r["veto"])): r
             for r in guard_report.read(data / "steps.tsv") if r["action"] == "sent"}
    with ZipFile(data / "masks.zip") as archive:
        for name in TITLES:
            images = []
            for r in logs[name]:
                t, gap = r["time"], gaps.get(name)
                if r["lie"] or not r["frame_fresh"] or (gap is not None and not 0 <= gap - t <= 4.9):
                    continue
                marks = [s for s in labels if s["walk"] == name and float(s["time"]) == t]
                frame = cv2.imread(str(masks.frames(runs, name) / r["frame"]))
                layers = masks.read(archive, name, r)
                image = panel(name, r, gap, frame, layers, marks, steps)
                images.extend([image] * (4 if name.startswith("w") else 3))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "996x411",
                            "-r", "2", "-i", "-", "-filter_complex",
                            "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none",
                            "-final_delay", "150", str(out / f"exp299-{name}.gif")],
                           input=b"".join(image.tobytes() for image in images), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.runs, args.out)
