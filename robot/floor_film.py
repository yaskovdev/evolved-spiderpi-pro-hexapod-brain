"""Exp288: compare the three sector masks and show delayed changes to the recorded decisions."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot import floor_replay as replay, guard_report, mat_replay
from robot.local_film import FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

PANELS = (("sector", "Original sectors"), ("disc", "Fill projected disc"), ("green", "Fill only green"))


def compare(title, frame, masks, pitch, j, readings, reference):
    image = Image.new("RGB", (978, 352), "white")
    d = ImageDraw.Draw(image)
    d.text((10, 7), title, font=FONT, fill=INK)
    for col, (key, text) in enumerate(PANELS):
        floor = masks[key]
        rays = replay.eyes_video.mask_rays(floor, replay.floor_seg.GAP, replay.live_brain.CAMERA_HEIGHT, pitch, 9)
        values = np.round(replay.live_brain.walls_of(rays, True), 3)
        assert values[j] == float(readings[key])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb[floor == 0] //= 2
        rgb[floor != masks["sector"]] = (40, 210, 220)
        panel = Image.fromarray(rgb).resize((320, 240))
        draw = ImageDraw.Draw(panel)
        for _, u, v, *_ in rays:
            draw.circle((u / 2, v / 2), 3, outline="white", width=2)
        _, u, v, *_ = rays[j]
        draw.circle((u / 2, v / 2), 9, outline="black", width=5)
        draw.circle((u / 2, v / 2), 8, outline="yellow", width=3)
        x = 5 + 324 * col
        image.paste(panel, (x, 56))
        d.rectangle((x, 30, x + 319, 55), fill=FAINT)
        d.rectangle((x + 276, 37, x + 310, 49), fill="yellow", outline=INK)
        d.text((x + 8, 35), text, font=FONT, fill=INK)
        d.text((x + 8, 301), f"Sector {j}    {values[j]:.3f} m", font=FONT, fill=INK)
    d.text((10, 327), "Yellow: selected sector     Cyan: pixels added to floor     Darkened: not floor     " + reference,
           font=FONT, fill=INK)
    return image


def examples(directory):
    rows = guard_report.read(directory / "rays.tsv")
    examples = [r for r in rows if r["sector"] != r["disc"] or r["sector"] != r["green"]
                or r["sector_conflict"] == "1"]
    frames = []
    for r in examples:
        w, i, j = int(r["walk"]), int(r["index"]), int(r["ray"])
        frame = cv2.imread(str(mat_replay.CAPTURES / f"frames{w}" / r["frame"]))
        title = f"Walk {w}     {r['time']} s     Same archived frame     Reported mat, not ground truth"
        with np.load(directory / f"mask-{w}-{i}.npz") as masks:
            frames.append(compare(title, frame, dict(masks), math.radians(16.9 if w <= 3 else 19.), j, r,
                                  "2 m: no return in range"))
    save_gif(frames, directory / "exp288-camera.gif", 1)

    frames = []
    for r in guard_report.read(directory / "occlusion.tsv"):
        pitch = math.radians(float(r["pitch"]))
        frame, masks = replay.occlusion(pitch, float(r["distance"]), math.radians(float(r["bearing"])))
        title = f"Mask control     Pitch {r['pitch']} deg     Disc {r['distance']} m     Bearing {r['bearing']} deg"
        frames.append(compare(title, frame, masks, pitch, int(r["ray"]), r, f"Leg alone: {r['leg']} m"))
    save_gif(frames, directory / "exp288-leg.gif", 1)


def commands(directory):
    rows = guard_report.read(directory / "commands.tsv")
    by_frame = {(r["view"], r["walk"], r["time"]): r for r in rows}
    frames = []
    for r in rows:
        w, t = r["walk"], float(r["time"])
        if r["view"] != "sector" or not (w == "5" and 167 <= t <= 176 or w == "7" and 63 <= t <= 72):
            continue
        image = Image.new("RGB", (774, 347), "white")
        d = ImageDraw.Draw(image)
        d.text((9, 6), f"Walk {w}     {t:.2f} s     Same history, different wall masks     Narrow check",
               font=FONT, fill=INK)
        with Image.open(mat_replay.CAPTURES / f"frames{w}" / r["frame"]) as raw:
            image.paste(raw.resize((416, 312)), (5, 30))
        d.rectangle((425, 30, 768, 342), fill=FAINT)
        d.text((436, 52), "Translation", font=FONT, fill=INK)
        d.text((600, 52), "Forward       Left", font=FONT, fill=INK)
        changed = False
        for i, (key, label) in enumerate((("logged", "Recorded"), *PANELS)):
            a = by_frame[key, w, r["time"]]
            prefix = "" if key == "logged" else "narrow_"
            y = 83 + 31 * i
            d.text((436, y), label, font=FONT, fill=INK)
            for j, field in enumerate(("forward", "side")):
                v = float(a[prefix + field])
                diff = bool(prefix) and v != float(r[prefix + field])
                changed |= diff
                d.text((600 + 76 * j, y), f"{v:+.3f}", font=FONT, fill=RED if diff else INK)
        d.text((436, 226), "Red: different from original sectors", font=FONT, fill=RED)
        d.text((436, 253), f"Turn unchanged: {float(r['turn']):+.2f}", font=FONT, fill=INK)
        d.text((436, 305), "Not a new trajectory", font=FONT, fill=GREEN)
        frames.extend([image] * (5 if changed else 1))
    save_gif(frames, directory / "exp288-commands.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    examples(args.directory)
    commands(args.directory)
