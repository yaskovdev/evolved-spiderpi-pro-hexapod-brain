"""Exp350. Recorded ranges and alternative sounders on the same five-Hz grid."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

ROWS = (("echo", "Real"), ("level_high", "High"), ("level_rim", "Level + rim"), ("nod_rim", "Nod + rim"),
        ("shift_rim", "Shift + rim"), ("nod_both", "Nod + both"))
SLOTS = (("disc-c0.5-e100", "50 cm, first"), ("disc-c0.5-eauto", "50 cm, second"),
         ("disc-c1.0-eauto", "1 m, second"))


def panel(draw, x, label, rows, step, start):
    draw.rectangle((x, 44, x + 327, 364), FAINT)
    draw.text((x + 10, 54), label, INK, font=FONT)
    if start:
        draw.line((x + 88 + 9 * start, 81, x + 88 + 9 * start, 323), GREEN, 2)
    for j, (key, name) in enumerate(ROWS):
        y = 99 + j * 41
        draw.text((x + 7, y), name, INK, anchor="lm", font=FONT)
        for k, row in enumerate(rows[:step + 1]):
            pos = x + 88 + 9 * k, y
            if not row[key]:
                draw.text(pos, "?", INK, font=FONT, anchor="mm")
                continue
            value = float(row[key])
            if 0. < value < 4.:
                draw.circle(pos, 3.7, RED if value < .60 else BLUE)
            else:
                draw.text(pos, "x", INK, font=FONT, anchor="mm")
        current = rows[step][key]
        text = "?" if not current else f"{100 * float(current):.1f}" if 0 < float(current) < 4 else "-"
        draw.text((x + 320, y), text, INK, font=FONT, anchor="rm")
    pitch = float(rows[step]["pitch_deg"])
    draw.text((x + 8, 335), f"t {float(rows[step]['time']):.2f} s    pitch proxy {pitch:+.2f} deg", INK, font=FONT)


def film(out, taped):
    data = guard_report.read(out / ("slots.tsv" if taped else "samples.tsv"))
    parts = []
    for walk, name in SLOTS if taped else (("a1", "A1"), ("a2", "A2"), ("b4", "B4, unresolved")):
        rows = [r for r in data if r["walk"] == walk]
        if not taped:
            onset = next(i for i, r in enumerate(rows) if int(r["first"]))
            rows = rows[onset - 5:onset + 15]
        parts.append((name, rows))
    frames = []
    title = "Treading at taped marks" if taped else "Returns aligned to first forward warning (green line)"
    for step in range(20):
        image = Image.new("RGB", (1012, 445), "white")
        draw = ImageDraw.Draw(image)
        draw.text((10, 12), f"Exp350  |  {title}  |  5 Hz  |  Slot {step + 1}/20  |  Ranges in cm", INK, font=FONT)
        for j, (name, rows) in enumerate(parts):
            panel(draw, 7 + j * 335, name, rows, step, 0 if taped else 5)
        draw.text((12, 379), "Red: below 60 cm. Blue: longer echo. x: no range. ?: no independent pose. "
                  "A missing pose is not open space.", INK, font=FONT)
        draw.text((12, 409), "High: upright rays. Rim: initial disc. Both: add floor. Nod: recorded pitch proxy. "
                  "Shift: same pitch one second out of step.", INK, font=FONT)
        frames.extend([image] * (7 if not taped and step == 5 else 1))
    name = "taped" if taped else "walks"
    save_gif(frames + [frames[-1]] * 8, out / f"exp350-{name}.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for taped in (False, True):
        film(args.out, taped)
