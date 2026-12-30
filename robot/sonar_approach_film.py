"""Exp338. Show the size and timing of proposed reductions, never a fictitious slowed walk."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.gap_film import HEIGHT, LEFT, RIGHT
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif


def panel(draw, top, label, ticks, firsts, seconds, now):
    def x(t):
        return LEFT + (RIGHT - LEFT) * t / seconds

    def y(fraction):
        return top + 136 - 102 * fraction

    draw.text((12, top), label, font=FONT, fill=INK)
    draw.rectangle((LEFT, y(1), RIGHT, y(0)), fill=FAINT)
    gap = firsts["any"]["gap"]
    if gap:
        last = float(gap)
        draw.rectangle((LEFT, y(1), x(last - .5), y(0)), fill="#d0ebdc")
        draw.rectangle((x(last), y(1), x(last + .25), y(0)), fill="#ffddc6")
        draw.text((RIGHT, top), f"Warn by {last - .5:.2f} s     Last visible gap {last:.2f} s",
                  anchor="ra", font=FONT, fill=INK)
    for frac in (1., .5, 0.):
        draw.line((LEFT, y(frac), RIGHT, y(frac)), "#a6b3c1")
        draw.text((LEFT - 6, y(frac)), f"{frac:.0%}", anchor="rm", font=FONT, fill=INK)
    for sec in range(seconds + 1):
        draw.text((x(sec), y(0) + 3), str(sec), anchor="ma", fill=INK, font=FONT)
    for r in ticks:
        t = float(r["time"])
        if t > now:
            break
        draw.circle((x(t), y(float(r["fixed"]))), 5, outline=RED, width=2)
        draw.circle((x(t), y(float(r["approach"]))), 3, fill=BLUE)
    draw.line((x(now), y(1), x(now), y(0)), INK)
    for i, (threshold, title) in enumerate((("any", "First cut"), ("half", "Half or less"))):
        r = firsts[threshold]
        t = r["first"]
        h = top + 33 + 55 * i
        draw.text((671, h), title, font=FONT, fill=INK)
        if t and float(t) <= now:
            colour = BLUE if not gap else GREEN if int(r["early"]) else RED
            draw.text((671, h + 20), f"{float(t):.2f} s, to {float(r['fraction']):.0%}", font=FONT, fill=colour)


def film(out, name, walks, seconds):
    ticks = guard_report.read(out / "ticks.tsv")
    events = guard_report.read(out / "first.tsv")
    data = [(title, [r for r in ticks if r["walk"] == walk],
             {r["threshold"]: r for r in events if r["walk"] == walk and r["rule"] == "approach"})
            for walk, title in walks]
    frames = []
    for k in range(seconds * 10 + 1):
        now = k / 10
        image = Image.new("RGB", (841, 100 + HEIGHT * len(data)), "white")
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), f"Exp338  |  Fraction of demand kept  |  Recorded time {now:.1f} s", font=FONT, fill=BLUE)
        draw.text((671, 8), "Original command", fill=INK, font=FONT)
        for j, item in enumerate(data):
            panel(draw, 40 + j * HEIGHT, *item, seconds, now)
        draw.text((12, image.height - 51), "Blue: project the command sent. Red ring: assume full forward. "
                  "No command changed in these recordings.", fill=INK, font=FONT)
        draw.text((12, image.height - 28), "Green: at least 0.5 s left. Orange: visible gap closes, not measured "
                  "contact. No band: no gap timing.", fill=INK, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 12, out / f"exp338-{name}.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    film(path, "box", [("wall-fold-3", "Box 3"), ("wall-fold-7", "Box 7, short approach"),
                       ("wall-fold-8", "Corner 8"), ("wall-fold-10", "Corner 10")], 4)
    film(path, "controls", [("chair-3", "Chair 3"), ("open-fold-1", "Free walk, folded arm"),
                            ("a1", "A1, likely clean landing"), ("a2", "A2, likely clean landing")], 8)
