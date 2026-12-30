"""Exp312. Show possible sources on the real time grid. No private phone images."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import echo_room, guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import landing, sonar_route, world2d
from spider.show import save_gif

WIDTH, HEIGHT, PPM = 352, 368, 150


def panel(room, row):
    def xy(p):
        return 9 + PPM * p[0], 15 - PPM * p[1]

    image = Image.new("RGB", (WIDTH, HEIGHT), FAINT)
    draw = ImageDraw.Draw(image)
    lo, hi = map(xy, room.patch)
    draw.rectangle((lo[0], hi[1], hi[0], lo[1]), "white", "#b4bac3")
    for box in room.boxes:
        draw.polygon([xy(p) for p in box.corners()], "#b89b7b")
    for p in room.legs:
        draw.circle(xy(p), PPM * echo_room.LEG, INK)
    draw.circle(xy(room.disc), PPM * landing.DISC, "#c1edd6", GREEN, 2)
    tag = "    First warning" if row["first"] == "1" else ""
    draw.text((9, 5), f"{row['walk'].upper()}   {float(row['time']):.2f} s{tag}", INK, font=FONT)
    echo = float(row["echo"])
    measured = f"{echo * 100:.1f} cm" if 0. < echo < world2d.SONAR_MAX else "no range"
    draw.text((9, HEIGHT - 25), f"Real: {measured}", RED, font=FONT)
    if row["timed"] == "0":
        draw.text((175, HEIGHT - 25), "No pose within 0.20 s", INK, font=FONT)
        return image
    pose = np.array([float(row[k]) for k in ("x", "y", "heading")])
    origin, h = echo_room.origin(pose)
    cast = float(row["cast"])
    for angle in h + world2d.SONAR_RAYS:
        end = origin + .60 * np.array([np.cos(angle), np.sin(angle)])
        draw.line((xy(origin), xy(end)), "#8197ae")
    draw.circle(xy(pose), 12, BLUE)
    draw.line((xy(pose), xy(origin)), INK, 4)
    if 0. < echo < .6:
        angles = h + np.linspace(*sonar_route.BEARINGS[[0, -1]], 51)
        points = origin + echo * np.column_stack((np.cos(angles), np.sin(angles)))
        draw.line([xy(p) for p in points], RED, 4)
    expected = f"{cast * 100:.1f} cm" if cast < world2d.SONAR_MAX else "no hit"
    draw.text((175, HEIGHT - 25), f"Rays: {expected}", INK, font=FONT)
    return image


def film(directory, walks):
    rows = guard_report.read(directory / "poses.tsv")
    parts = []
    for walk in walks:
        samples = [r for r in rows if r["walk"] == walk and not float(r["shift"]) and r["height"] == "inf"]
        start = next(i for i, r in enumerate(samples) if int(r["first"]))
        disc = np.array([float(samples[0][k]) for k in ("disc_x", "disc_y")])
        room = echo_room.Scene(float(samples[0]["scale"]), disc)
        parts.append((room, samples, start))
    frames = []
    for step in range(-5, 21):
        image = Image.new("RGB", ((WIDTH + 5) * len(parts), HEIGHT + 90), "white")
        draw = ImageDraw.Draw(image)
        draw.text((8, 6), "Exp312   |   Relative to first warning on each walk   |   Unadjusted poses", INK, font=FONT)
        for i, (room, samples, start) in enumerate(parts):
            if 0 <= start + step < len(samples):
                image.paste(panel(room, samples[start + step]), ((WIDTH + 5) * i, 31))
        draw.text((8, HEIGHT + 39), "Blue: body centre and sonar. Lines: first 60 cm of the three rays. "
                  "Red arc: measured range below 60 cm, +/-16 degrees.", INK, font=FONT)
        draw.text((8, HEIGHT + 62), "Green: initial mat. Brown: boxes. Dots: legs. Grey: not surveyed. "
                  "No hit on these objects does not mean clear.", INK, font=FONT)
        frames.extend([image] * (9 if not step else 1))
    save_gif(frames + [frames[-1]] * 5, directory / f"exp312-{'-'.join(walks)}.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("walks", nargs=3)
    args = parser.parse_args()
    film(args.directory, args.walks)
