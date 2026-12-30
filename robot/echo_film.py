"""Show the observed sonar clock and proposed, not executed, paths on the turns of exp307."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import echo_clock
from robot.guard_report import read
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

WIDTH, HEIGHT = 882, 386


def panel(draw, x, name, samples, axis, check, show):
    def xy(p):
        return x + 184 - p[1] * 171, 289 - p[0] * 171

    label = "One reading per second" if name == "sparse" else "All except the withheld phase"
    draw.rectangle((x, 35, x + 368, 316), fill=FAINT)
    draw.text((x + 8, 40), label, font=FONT, fill=INK)
    draw.circle(xy((0., 0.)), 5, fill=INK)
    draw.circle(xy((1., 0.)), 6, outline=GREEN, width=2)
    for angle in (-42, 42):
        a = math.radians(angle)
        draw.line([xy((0., 0.)), xy((math.cos(a), math.sin(a)))], "#bdc8d3")
    count = 0
    for r in samples:
        phase = int(r["phase"])
        held = int(check["withheld"])
        withheld = phase == held
        if (withheld and not show) or (not withheld and name == "sparse" and phase != (held + 2) % 5):
            continue
        angle, echo = float(r["angle"]) - axis, float(r["echo"])
        a = math.radians(angle)
        ray = np.array([math.cos(a), math.sin(a)])
        if r["usable"] != "True":
            draw.text(xy(ray * 1.14), "x", anchor="mm", font=FONT, fill=RED if withheld else "#7e8a99")
            continue
        count += not withheld
        colour = RED if withheld else BLUE
        draw.line([xy(ray * .115), xy(ray * min(1.17, .115 + echo))], colour)
        if echo < 1.05:
            pts = echo_clock.points([angle], [echo])
            draw.line([xy(p) for p in pts], colour, 2)
            draw.circle(xy(pts[2]), 3, fill=colour)
    text = f"{count} usable"
    if show:
        bend = float(check[name])
        draw.line([xy(p) for p in echo_clock.path(bend)], GREEN, 3)
        value = check[f"{name}_cm"]
        result = f"{float(value):.1f} cm" if value else "no check"
        text += f"    Offset {bend * 100:+.0f} cm    Intrusion: {result}"
    draw.text((x + 10, 294), text, font=FONT, fill=INK)


def film(out, turn, index, phase):
    def rows(table):
        return [r for r in read(out / f"{table}.tsv") if r["turn"] == turn and int(r["sector"]) == index]

    data = rows("ticks")
    check, = [r for r in rows("checks") if int(r["withheld"]) == phase]
    sector, = rows("sectors")
    axis = float(sector["axis"])
    frames = []
    for i in range(1, len(data) + 2):
        show = i > len(data)
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        draw = ImageDraw.Draw(image)
        t = float(data[min(i, len(data)) - 1]["time"])
        draw.text((12, 9), f"Exp307    |    {turn}    |    Sector {index}    |    Recorded turn at {t:.2f} s",
                  font=FONT, fill=INK)
        draw.text((WIDTH - 10, 9), f"All readings: largest gap {float(sector['gap']):.1f} deg" if show
                  else "Real ranges and gyro", font=FONT, fill=INK, anchor="ra")
        for x, name in ((41, "sparse"), (473, "dense")):
            panel(draw, x, name, data[:i], axis, check, show)
        draw.text((16, 326), "Blue: used     Red: withheld until scoring     x: unusable     Long rays cut at 1.17 m",
                  font=FONT, fill=INK)
        draw.text((16, 352), "Green: proposed path to a hypothetical goal 1 m ahead. No walk, no observed collisions.",
                  font=FONT, fill=GREEN)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 12, out / f"exp307-{turn}-{index}-{phase}.gif", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for example in (("turn-l2", 1, 2), ("turn-l2", 2, 3), ("turn-r2", 1, 4), ("turn-r2", 3, 4),
                    ("turn-room", 1, 1)):
        film(args.out, *example)
