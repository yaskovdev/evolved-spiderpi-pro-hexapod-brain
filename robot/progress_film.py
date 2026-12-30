"""Show changes in P(low progress) on the recorded path, not a counterfactual walk."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from robot.lie_check import log_of
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from robot.mat_replay import CAPTURES
from spider.show import save_gif


def film(directory, rows, walk, start, stop, parallax=False):
    frames = []
    images = {r["time"]: r["frame"] for r in log_of(walk)}
    for r in rows:
        a, b = float(r["start"]), float(r["time"])
        if int(r["walk"]) != walk or not start <= round(a) < stop:
            continue
        height = 510 if parallax else 480
        image = Image.new("RGB", (838, height), "white")
        d = ImageDraw.Draw(image)
        d.text((10, 8), f"Walk {walk}     |     {a:.2f} to {b:.2f} s     |     Two consecutive onboard frames",
               fill=INK, font=FONT)
        for j, t in enumerate((a, b)):
            with Image.open(CAPTURES / f"frames{walk}" / images[t]) as raw:
                image.paste(raw.resize((408, 306)), (7 + 416 * j, 34))
        d.rectangle((8, 347, 829, height - 8), fill=FAINT)
        d.text((18, 352), "Travel over one step", fill=INK, font=FONT)
        estimate = ("residual", "After rotation", BLUE) if parallax else ("images", "With images", BLUE)
        for j, (k, name, color) in enumerate((("odom", "Odometry", INK), estimate,
                                              ("truth", "Overhead", GREEN))):
            y = 380 + 29 * j
            d.text((18, y), name, fill=color, font=FONT)
            text = "no pair"
            if r[k]:
                cm = 100 * float(r[k])
                d.line((121, y + 8, 121 + min(270, cm * 10), y + 8), color, 8)
                text = f"{cm:.1f} cm"
            d.text((397, y), text, fill=color, font=FONT)
        d.text((490, 352), "Chance of moving less than half", fill=INK, font=FONT)
        methods = [("p_base", "No images"), ("p_images", "With images")]
        if parallax:
            methods[1:] = [("p_raw", "Raw image flow"), ("p_residual", "After rotation")]
            detail = f"{r['matches']} matches" if r["support"] else "No reliable flow: using no-image estimate"
            d.text((18, 468), detail, fill=INK, font=FONT)
        for j, (key, name) in enumerate(methods):
            y = 380 + 29 * j
            d.text((490, y), name, fill=INK, font=FONT)
            d.text((661, y), f"{100 * float(r[key]):.0f}%", fill=BLUE if j else INK, font=FONT)
        note = "No overhead label" if not r["low"] else "Low progress" if int(r["low"]) else "Not low"
        if not int(r["eligible"]):
            note = "Outside scored steps"
        d.text((490, height - 42), note + ("    |    Stall flag" if int(r["stalled"]) else ""), fill=RED, font=FONT)
        frames.extend([image] * (6 if r["stalled"] == "1" else 3))
    number = 294 if parallax else 279
    save_gif(frames + [frames[-1]] * 4, directory / f"exp{number}-walk{walk}-{start}.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--parallax", nargs=3, type=int, action="append", metavar=("WALK", "START", "STOP"))
    args = parser.parse_args()
    directory = args.directory
    with (directory / "steps.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for clip in args.parallax or ((7, 64, 70), (5, 109, 114), (5, 141, 150)):
        film(directory, rows, *clip, parallax=bool(args.parallax))
