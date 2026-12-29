"""Plot the recorded vectors and paired open-floor attempts from exp273's saved tables and tracks."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spider import forage2d, mat_return
from spider.show import save_gif

INK, BLUE, RED, GREEN, FAINT = "#203046", "#1a71bd", "#c44b18", "#008562", "#edf2f6"
FONT = ImageFont.load_default(14)


def vectors(directory):
    with (directory / "vectors.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["walk"] == "5"]
    frames = []
    for r in rows:
        t = float(r["time"])
        if not (87 < t < 102 or 165 < t < 178):
            continue
        image = Image.new("RGB", (770, 315), "white")
        d = ImageDraw.Draw(image)
        label = "fresh sighting" if int(r["seen"]) else f"last seen {r['age']} s ago" if r["age"] else "no target"
        d.text((12, 7), f"Walk 5     {t:.2f} s     {label}", fill=INK, font=FONT)
        d.text((420, 7), "Overhead disc", fill=GREEN, font=FONT)
        d.text((570, 7), "Estimated vector", fill=RED, font=FONT)
        for j, (key, name) in enumerate((("A", "A   Existing filter"), ("N", "N   Match deferred"),
                                         ("L", "L   Short odometry"))):
            left, centre = j * 256, (j * 256 + 128, 163)
            d.rectangle((left + 5, 32, left + 253, 279), fill=FAINT)
            d.text((left + 12, 38), name, font=FONT, fill=INK)
            d.circle(centre, 50, outline="#bac9d7")
            for arm, color in ((key, RED), ("truth", GREEN)):
                if r[f"{arm}_x"]:
                    x, y = float(r[f"{arm}_x"]), float(r[f"{arm}_y"])
                    p = centre[0] + 50 * x, centre[1] - 50 * y
                    d.line((centre, p), fill=color, width=2)
                    d.circle(p, 6 if arm == key else 9, outline=color, width=3)
            d.circle(centre, 5, fill=BLUE)
            label = f"error {float(r[key]):.2f} m" if r[key] else "no overhead fix" if not r["truth_x"] else "no target"
            d.text((left + 12, 253), label, fill=INK, font=FONT)
        d.text((12, 287), "Centred on the robot, axes fixed at the start. Grey circle: 1 m. Two excerpts.", fill=INK,
               font=FONT)
        frames.extend([image] * (7 if int(r["disputed"]) else 2))
    save_gif(frames, directory / "exp273-walk5.gif", 7)


def attempt(directory, seed):
    i = mat_return.SEEDS.index(seed)
    names = {"memory": "Memory alone", "visible": "While visible", "local": "Sight + 12 s memory"}
    tracks = {}
    for name in names:
        with np.load(directory / f"{name}.npz") as f:
            tracks[name] = {k: f[k][i] if k == "memory" else f[k][:, i] for k in f.files}
    frames = []
    for t in range(mat_return.LIMIT):
        image = Image.new("RGB", (900, 369), "white")
        d = ImageDraw.Draw(image)
        d.text((12, 6), f"1 m memory error     seed {seed}     {t} s", fill=INK, font=FONT)
        for x, title, color in ((410, "Mat", GREEN), (490, "Robot", BLUE), (580, "Target", RED),
                                (690, "Cross: old memory", INK)):
            d.text((x, 6), title, font=FONT, fill=color)
        for j, (key, track) in enumerate(tracks.items()):
            left = j * 300

            def xy(p):
                return left + 36 + 56 * p[0], 179 - 56 * p[1]

            p, h = track["pos"][t], track["yaw"][t]
            panel = Image.new("RGB", (290, 232), FAINT)
            if not track["asleep"][t]:
                rays = np.pad(np.linspace(-forage2d.FIELD, forage2d.FIELD, 30), 1, mode="edge")
                ranges = np.full_like(rays, forage2d.REACH)
                ranges[[0, -1]] = forage2d.MAT_NEAR / math.cos(forage2d.FIELD)
                eye = p + forage2d.CAMERA_X * np.array([math.cos(h), math.sin(h)])
                edges = eye + ranges[:, None] * np.column_stack((np.cos(h + rays), np.sin(h + rays)))
                region = [(x - left - 5, y - 60) for x, y in map(xy, edges)]
                ImageDraw.Draw(panel).polygon(region, fill="#d1e4ee")
            d.rectangle((left + 5, 32, left + 295, 328), fill=FAINT)
            image.paste(panel, (left + 5, 60))
            d.text((left + 12, 40), names[key], font=FONT, fill=INK)
            if t:
                d.line([xy(q) for q in track["pos"][:t + 1]], fill=BLUE, width=2)
            d.circle(xy((3., 0.)), 8.4, fill=GREEN)
            x, y = xy(track["memory"])
            d.line((x - 7, y, x + 7, y), INK, 2)
            d.line((x, y - 7, x, y + 7), INK, 2)
            if not track["asleep"][t]:
                d.circle(xy(track["target"][t]), 6, outline=RED, width=2)
            d.circle(xy(p), 15, outline=BLUE, width=3)
            d.circle(xy(p), 3, fill=BLUE)
            note = ("down" if track["asleep"][t] else "sees mat" if track["seen"][t] else
                    "blind, old memory")
            if track["use"][t] and not track["seen"][t] and not track["asleep"][t]:
                age = t - np.flatnonzero(track["seen"][:t])[-1]
                note = f"tracking, last seen {age} s ago"
            d.text((left + 12, 298), f"{note}   |   {np.linalg.norm(p - (3., 0.)):.2f} m", fill=INK, font=FONT)
        d.text((12, 339), "Disc: 15 cm tolerance. Distance is centre to centre. Shaded sector: where a mat can be seen.",
               fill=INK, font=FONT)
        frames.append(image)
        if all(s["asleep"][t] for s in tracks.values()):
            break
    save_gif(frames + [frames[-1]] * 12, directory / f"exp273-approach-{seed}.gif", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    vectors(args.directory)
    for seed in args.seeds:
        attempt(args.directory, seed)
