"""Compare the archived observations and the scored returns of exp281 and exp282."""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot import mat_detector as eye, rim
from robot.lie_check import HEIGHT
from robot.local_film import FAINT, FONT, GREEN, INK, RED
from robot.mat_replay import CAPTURES
from robot.near_report import panel
from spider import mat_return, rim_return
from spider.landing import DISC
from spider.show import save_gif


def read(directory, name):
    with (directory / f"{name}.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def vector(x, y):
    side = round(100 * y)
    direction = f"{abs(side)} {'left' if side > 0 else 'right'}" if side else "centred"
    return f"{100 * x:.0f} cm ahead, {direction}"


def marked(frame, pitch, row, key):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(image)
    if key in ("outline", "pooled"):
        d.polygon([tuple(p) for p in rim.OUTLINE], outline="#ffd143", width=3)
    else:
        top, left, right = eye.CLAWS
        d.rectangle((left, top, right, 479), outline="#ffd143", width=3)
    if not row[key + "_x"]:
        return image, "No measurement"
    x, y = (float(row[key + "_" + k]) for k in "xy")
    a = np.linspace(0., math.tau, 180)
    u, v = eye.ground_to_image(x + DISC * np.cos(a), y + DISC * np.sin(a), HEIGHT, math.radians(pitch))
    d.line(list(zip(u, v)), fill="#03e8ff", width=4)
    u, v = eye.ground_to_image(x, y, HEIGHT, math.radians(pitch))
    d.line((u - 8, v, u + 8, v), "#03e8ff", 4)
    d.line((u, v - 8, u, v + 8), "#03e8ff", 4)
    label = vector(x, y)
    if row[key + "_error"]:
        label += f"    |    Off {100 * float(row[key + '_error']):.1f} cm"
    return image, label


def compare(title, views, note, limit=0.12):
    image = Image.new("RGB", (996, 367), "white")
    d = ImageDraw.Draw(image)
    d.text((10, 6), title, fill=INK, font=FONT)
    for j, (name, frame, pitch, row, key) in enumerate(views):
        x = 332 * j + 6
        d.rectangle((x, 32, x + 319, 332), fill=FAINT)
        d.text((x + 7, 38), name, fill=INK, font=FONT)
        overlay, label = marked(frame, pitch, row, key)
        image.paste(overlay.resize((320, 240)), (x, 61))
        error = row[key + "_error"]
        color = RED if error and float(error) > limit else GREEN if error else INK
        d.text((x + 7, 308), label, fill=color, font=FONT)
    d.text((10, 342), "Yellow: exclusion    |    Cyan: measured disc    |    " + note, fill=INK, font=FONT)
    return image


def recorded(base, outline):
    frames = []
    sheet_frames = []
    for old, new in zip(read(base, "walks"), read(outline, "walks"), strict=True):
        assert all(old[k] == new[k] for k in ("walk", "frame", "captured", "x", "y", "near"))
        w, t, pitch = old["walk"], float(old["time"]), float(old["pitch"])
        sheet = w == "3" and 123 <= round(t) <= 129
        if not int(old["near"]) and not sheet:
            continue
        frame = cv2.imread(str(CAPTURES / f"frames{w}" / old["frame"]))
        views = [(label, frame, pitch, data, name) for label, data, name in (
            ("Ordinary detector", old, "old"), ("Rim, wide mask", old, "rim"), ("Rim, claw outline", new, "pooled"))]
        if sheet:
            image = compare(f"Walk 3    |    {t:.2f} s    |    Recorded pitch {pitch} deg", views, "White paper")
            sheet_frames.extend([image] * (8 if round(t) == 126 else 2))
            continue
        lie = w == "7" and t == 73
        title = f"Walk {w}    |    {t:.2f} s    |    " + ("Lie command" if lie else "Recorded view")
        truth = vector(float(old["x"]), float(old["y"]))
        image = compare(title, views, f"Overhead at capture: {truth} (from lens)")
        frames.extend([image] * (9 if lie else 2))
    save_gif(frames, outline / "exp282-walks.gif", 3)

    frames = []
    pairs = list(zip(read(base, "controls"), read(outline, "controls"), strict=True))
    for film, title in (("disc-c0.5-e100", "10 ms"), ("disc-c0.5-eauto", "Auto")):
        source = CAPTURES.parent / f"disc-20261227/{film}.npz"
        for i, (raw, (old, new)) in enumerate(zip(eye.frames_of(source), (p for p in pairs if p[0]["film"] == film),
                                                   strict=True)):
            assert new["film"] == film and int(old["index"]) == int(new["index"]) == i
            if i % 4:
                continue
            views = [(label, raw, 16.9, data, name) for label, data, name in (
                ("Wide mask", old, "rim"), ("Claw outline", new, "outline"), ("Pool if needed", new, "pooled"))]
            frames.append(compare(f"27 Dec    |    {title}    |    Frame {i}", views, "Disc at the 50 cm tape mark"))
    save_gif(frames + [frames[-1]] * 6, outline / "exp282-tape.gif", 5)

    old, new = next((a, b) for a, b in pairs if a["film"] == b["film"] == "sheet")
    sheet = cv2.imread(str(CAPTURES / "frames3/00126-0126.01.jpg"))
    views = [(label, sheet, 19., data, name) for label, data, name in (
        ("Ordinary detector", old, "old"), ("Wide mask", old, "rim"), ("Claw outline + pool", new, "pooled"))]
    control = compare("Walk 3    |    126 s    |    Same image at the control pitch of 19 deg", views,
                      "Negative control, not a mat")
    save_gif(sheet_frames + [control] * 8, outline / "exp282-sheet.gif", 3)


def projected(base):
    floor = rim_return.background()
    rows = {(int(r["pitch"]), round(1000 * float(r["x"]))): r for r in read(base, "grid") if float(r["y"]) == 0}
    frames = []
    for mm in range(825, 175, -25):
        views = []
        for pitch in rim_return.PITCHES:
            frame = rim_return.composite(floor, pitch, mm / 1000, 0.)
            views.append((f"True pitch {pitch} deg", frame, 50., rows[pitch, mm], "rim"))
        frames.append(compare(f"Synthetic disc    |    {mm / 10:.1f} cm ahead    |    All fits assume 50 degrees",
                              views, "Old detector silent throughout. No physical tilt measured.", 0.05))
    save_gif(frames + [frames[-1]] * 5, base / "exp281-pitch.gif", 3)


def approach(base, seed, slip, arms):
    batch, i = divmod(seed - rim_return.FIRST, rim_return.BATCH)
    first = rim_return.FIRST + batch * rim_return.BATCH
    tracks = []
    for arm, name in arms:
        with np.load(base / f"{first}-{slip}-{arm}.npz") as data:
            track = {k: data[k][i] if k in ("start", "memory") else data[k][:, i] for k in data.files}
            tracks.append((track, name))
    frames = []
    for t in range(mat_return.LIMIT):
        image = Image.new("RGB", (936, 391), "white")
        d = ImageDraw.Draw(image)
        d.text((10, 8), f"Simulation    |    Seed {seed}    |    {'Slip' if slip else 'No slip'}    |    {t} s",
               fill=INK, font=FONT)
        for j, (track, name) in enumerate(tracks):
            title = name + ("   |   Tilted" if track["down"][t] and not track["asleep"][t] else "")
            image.paste(panel(track, t, title), (6 + 310 * j, 35))
        d.text((10, 362), "Blue: belly and heading    |    Green: mat    |    Red: target    |    Scale follows robot",
               fill=INK, font=FONT)
        frames.append(image)
        if all(track["asleep"][t] for track, _ in tracks):
            break
    save_gif(frames + [frames[-1]] * 10, base / f"exp281-{seed}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("outline", type=Path)
    args = parser.parse_args()
    recorded(args.base, args.outline)
    projected(args.base)
    for seed in (281479, 281506):
        approach(args.base, seed, 1, (("L", "Walk"), ("old50", "Old detector"), ("rim50", "Rim fit")))
    approach(args.base, 281418, 1, (("old50", "Old detector"), ("D", "Ideal view"), ("rim50", "Rim fit")))
    approach(args.base, 281072, 0, tuple((f"rim{p}", f"True pitch {p} deg") for p in rim_return.PITCHES))
