"""Exp347. The three virtual landmarks under phone and onboard motion, one frame per matched decision."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import guard_report, two_time_motion as motion
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

COLORS = dict(still=INK, client=BLUE, turn="#8457b0", gait=RED, phone=GREEN)
SCALE = 250


def panel(d, left, name, row):
    def change(prefix):
        move = np.array([float(row[prefix + k]) for k in ("x", "y", "deg")])
        return motion.transport(motion.POINTS, move) - motion.POINTS

    d.text((left + 8, 85), f"{name.title()}    {float(row['cm']):.1f} cm", fill=COLORS[name], font=FONT)
    actual, predicted = change("real_"), change("")
    for j, (angle, a, p) in enumerate(zip((-30, 0, 30), actual, predicted, strict=True)):
        x, y = left + 110, 163 + j * 92
        d.rectangle((left + 4, y - 42, left + 216, y + 42), fill=FAINT)
        d.text((left + 9, y - 39), f"{angle:+d} deg", font=FONT, fill=INK)
        d.line((x - 95, y, x + 95, y), fill="white", width=2)
        d.line((x, y - 38, x, y + 38), fill="white", width=2)
        for delta, color, radius in ((a, GREEN, 7), (p, COLORS[name], 4)):
            end = x - SCALE * delta[1], y - SCALE * delta[0]
            d.line(((x, y), end), fill=color, width=2)
            d.circle(end, radius, outline=color, width=3)


def film(out):
    records = [r for r in guard_report.read(out / "frames.tsv") if r["setting"] == motion.PRIMARY]
    scored = {(r["walk"], r["decision"], r["model"]): r for r in guard_report.read(out / "points.tsv")
              if r["setting"] == motion.PRIMARY}
    walks = list(dict.fromkeys(r["walk"] for r in records))
    frames = []
    for r in records:
        if r["reason"]:
            continue
        key = r["walk"], r["decision"]
        image = Image.new("RGB", (890, 553), "white")
        d = ImageDraw.Draw(image)
        age = 1000 * (float(r["request"]) - float(r["receipt"]) + .1)
        yaw = float(scored[*key, "still"]["real_deg"])
        d.text((12, 9), f"Exp347   |   {key[0].upper()}   decision {key[1]}   |   Image age {age:.0f} ms"
               f"   |   Phone turn {yaw:+.1f} deg   |   Mean error at three virtual points", font=FONT, fill=INK)
        d.text((12, 35), "Displacement from each old point in body axes. Forward up, left to the left."
               "   Large green ring: phone.   Small: estimate.", font=FONT, fill=INK)
        d.line((13, 65, 13 + SCALE / 10, 65), fill=INK, width=3)
        d.text((47, 65), "10 cm     |     1 m from the eye at exposure. No detector or motion after the request.",
               anchor="lm", font=FONT, fill=INK)
        for j, name in enumerate(motion.MODELS):
            panel(d, 5 + j * 220, name, scored[*key, name])
        d.text((13, 404), "Decisions from left to right   |   Blue: scored    Grey: first or missing fix"
               "    Orange: no unique frame", font=FONT, fill=INK)
        for f in records:
            side, line = divmod(walks.index(f["walk"]), 6)
            x, y = 18 + side * 440, 437 + 19 * line
            if f["decision"] == "1":
                d.text((x, y), f["walk"].upper(), anchor="lm", font=FONT, fill=INK)
            x += 23 + 16 * int(f["decision"])
            color = {"": BLUE, "unmatched": RED}.get(f["reason"], "#c8d3df")
            d.circle((x, y), 5, fill=color)
            if (f["walk"], f["decision"]) == key:
                d.circle((x, y), 8, outline=INK, width=2)
        frames.extend([image] * (4 if key in (("b1", "18"), ("b4", "8"), ("a3", "14")) else 1))
    save_gif(frames, out / "exp347-motion.gif", 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
