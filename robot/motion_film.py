"""Exp309. Overlay a real increment and its predictions without showing the room."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from robot.return_body import HZ
from spider.show import save_gif

KEYS = (("gait", "Gait", BLUE), ("motors", "Motor targets", RED),
        ("gyro", "Command + gyro", GREEN), ("phone", "Phone fixes", INK))
WIDTH, HEIGHT, SCALE = 304, 335, 360


def panel(walk, data, seconds, keys=KEYS):
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(image)
    d.rectangle((3, 30, WIDTH - 4, 262), fill=FAINT)
    paths = np.vstack([data[name] for name, _, _ in keys])
    centre = (paths.max(axis=0) + paths.min(axis=0))[:2] / 2
    origin = np.array([WIDTH / 2, 146]) - centre * [SCALE, -SCALE]
    for k in range(-6, 7):
        x, y = origin + k * SCALE / 10
        if 4 < x < WIDTH - 4:
            d.line((x, 30, x, 262), fill="white", width=2)
        if 30 < y < 262:
            d.line((4, y, WIDTH - 4, y), fill="white", width=2)
    d.circle(tuple(origin), 6, outline=INK, width=2)
    d.text((9, 4), f"{walk.upper()}   +{min(seconds, data['time'][-1]):.2f} s", font=FONT, fill=INK)
    for i, (name, label, colour) in enumerate(keys):
        path = data[name]
        phone = name == "phone"
        times = data["time"] if phone else np.arange(len(path)) / HZ
        visible = path[times <= seconds]
        points = visible[:, :2] * [SCALE, -SCALE] + origin
        if phone:
            for p in points:
                d.circle(tuple(p), 2, fill=colour)
        elif len(points) > 1:
            d.line(list(map(tuple, points)), fill=colour, width=2)
        angle = visible[-1, 2]
        x, y = points[-1]
        d.circle((x, y), 4, fill=colour)
        a = math.radians(angle)
        d.line((x, y, x + 24 * math.cos(a), y - 24 * math.sin(a)), fill=colour, width=3)
        left, top = 12 + i % 2 * 147, 266 + i // 2 * 34
        d.text((left, top), label, font=FONT, fill=colour)
        d.text((left, top + 15), f"{angle:+.1f} deg", font=FONT, fill=colour)
    return image


def film(out, walks):
    histories = {}
    for walk in walks:
        with np.load(out / f"{walk}.npz") as data:
            histories[walk] = dict(data)
    frames = []
    end = max(max(v["time"][-1], (len(v["gait"]) - 1) / HZ) for v in histories.values())
    for k in range(math.ceil(20 * end) + 1):
        image = Image.new("RGB", (WIDTH * len(walks), HEIGHT + 34), "white")
        for j, (walk, data) in enumerate(histories.items()):
            image.paste(panel(walk, data, k / 20), (j * WIDTH, 0))
        ImageDraw.Draw(image).text((10, HEIGHT + 6), "Exp309    |    Grid: 10 cm    |    Start facing right"
                                   "    |    Black dots: phone fixes only, held until next fix", font=FONT, fill=INK)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 20, out / f"exp309-{'-'.join(walks)}.gif", 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("walks", nargs=3)
    args = parser.parse_args()
    film(args.out, args.walks)
