"""Exp345. The two actual decision frames, movement in between and the predicted second detection."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import command_views, guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif


def x(seconds):
    return 98 + seconds * 304


def film(out):
    rows = [r for r in guard_report.read(out / "commands.tsv")
            if r["setting"] == command_views.PRIMARY and r["arm"] == "stock"]
    scores = {r["walk"]: r for r in guard_report.read(out / "scores.tsv")
              if r["setting"] == command_views.PRIMARY and r["error"] == "raw"}
    frames = []
    for tick in range(27):
        t = tick / 20
        image = Image.new("RGB", (937, 548), "white")
        d = ImageDraw.Draw(image)
        d.text((12, 8), f"Exp345   |   Decisions 1 and 2 on the real robot   |   {t:.2f} s from first exposure",
               font=FONT, fill=INK)
        for left, text in ((12, "Walk"), (78, "First"), (219, "Blue: command active"), (457, "Second"),
                           (550, "Stock matched"), (697, "View: chance of detection")):
            d.text((left, 36), text, font=FONT, fill=INK)
        for i, r in enumerate(rows):
            y = 80 + 36 * i
            d.rectangle((9, y - 16, 927, y + 15), fill=FAINT)
            d.text((17, y), r["walk"].upper(), font=FONT, fill=INK, anchor="lm")
            end = float(r["interval"])
            start = end - float(r["after_move"])
            d.line((x(0), y, x(end), y), fill="white", width=4)
            if t >= start:
                d.line((x(start), y, x(min(t, end)), y), fill=BLUE, width=4)
                d.text((589, y), "yes" if int(r["matched"]) else "no", font=FONT, fill=INK, anchor="lm")
            for j, s in enumerate((0., end)):
                if t >= s:
                    seen = int(r[f"raw{j}"])
                    d.circle((x(s), y), 6, fill=GREEN if seen else RED)
                    if j:
                        d.text((459, y), "found" if seen else "blank", font=FONT,
                               fill=GREEN if seen else RED, anchor="lm")
            if t < end:
                continue
            if r["reason"]:
                d.text((695, y), "No rim reference", font=FONT, fill=INK, anchor="lm")
            else:
                p = float(scores[r["walk"]]["view"])
                d.line((695, y, 854, y), fill="white", width=6)
                d.line((695, y, 695 + 159 * p, y), fill=INK, width=6)
                d.line((782, y - 7, 782, y + 7), fill=BLUE, width=2)
                d.text((874, y), f"{p:.0%}", font=FONT, fill=INK, anchor="lm")
        d.text((12, 513), "Green: detected.   Orange: missed.   Blue notch: Reset (55%).   No first command matched"
               " Region, Wait, SpinHold or Joint.", font=FONT, fill=INK)
        frames.extend([image] * (28 if tick == 26 else 1))
    save_gif(frames, out / "exp345-command.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
