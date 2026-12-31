"""Exp357. Held-out probabilities at the recorded ticks, not sampled alarms."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

WALKS = (("a1", 10, "A1, likely hit"), ("a2", 8, "A2, likely hit"), ("a3", 11, "A3, abort"),
         ("b4", 18, "B4, unresolved"))
CHECKS = (("disc-c0.5-e100", 0, "50 cm, first"), ("disc-c0.5-eauto", 0, "50 cm, second"),
          ("disc-c1.0-eauto", 0, "1 m, second"), ("open-fold-1", 0, "Free, folded"))
LINES = (("beam", "next", "#7c8698", "Beam only"), ("both", "marginal", BLUE, "Memory, no real echoes"),
         ("both", "next", GREEN, "Memory, previous real bit"))


def panel(draw, y, title, data, step):
    def x(i):
        return 157 + 30 * i

    draw.rectangle((8, y, 953, y + 135), FAINT)
    draw.text((17, y + 5), title, INK, font=FONT)
    for level in (0, .5, 1):
        v = y + 85 - round(level * 70)
        draw.line((x(0), v, x(19), v), "#d3dae3")
        draw.text((745, v), f"{level:.0%}", INK, font=FONT, anchor="lm")
    draw.text((17, y + 94), "Real echo", INK, font=FONT)
    draw.text((17, y + 114), "Geometry", INK, font=FONT)
    for i, r in enumerate(data["both"][:step + 1]):
        draw.circle((x(i), y + 101), 6, fill=RED if int(r["short"]) else "white", outline=INK)
        if r["beam"] == "-1":
            draw.rectangle((x(i) - 9, y + 8, x(i) + 9, y + 89), "#d3dae3")
        symbol = {"-1": "?", "0": "-", "1": "U", "2": "R"}[r["beam"]]
        draw.text((x(i), y + 122), symbol, INK, font=FONT, anchor="mm")
    for j, (arm, key, colour, _) in enumerate(LINES):
        previous = None
        for i, r in enumerate(data[arm][:step + 1]):
            if not r[key]:
                previous = None
                continue
            point = x(i), y + 85 - round(70 * float(r[key]))
            if previous is not None:
                draw.line((previous, point), colour, 2)
            draw.circle(point, 4 - j, fill=colour)
            previous = point
        now = data[arm][step][key]
        draw.text((897, y + 15 + 28 * j), f"{float(now):.1%}" if now else "?", colour, font=FONT, anchor="rm")
    now = data["both"][step]
    label = f"{float(now['time']):.2f} s" if "time" in now else f"Slot {step + 1}"
    draw.text((17, y + 36), label, INK, font=FONT)
    draw.text((897, y + 102), "Short" if int(now["short"]) else "Not short", INK, font=FONT, anchor="rm")


def film(out, controls):
    title, source, cases = ("Separate controls", "slots", CHECKS) if controls else ("Real approaches", "traces", WALKS)
    rows = guard_report.read(out / f"{source}.tsv")
    panels = []
    for walk, start, label in cases:
        data = {arm: [r for r in rows if r["walk"] == walk and r["arm"] == arm][start:start + 20]
                for arm in ("beam", "both")}
        for part in data.values():
            if len(part) != 20 or [r["tick"] for r in part] != [r["tick"] for r in data["both"]]:
                raise ValueError("unmatched film")
        panels.append((label, data))
    frames = []
    for step in range(20):
        image = Image.new("RGB", (962, 695), "white")
        draw = ImageDraw.Draw(image)
        draw.text((15, 7), f"Exp357   |   {title}   |   Probability of an echo below 60 cm at this tick   |   5 Hz",
                  INK, font=FONT)
        for x, (_, _, colour, text) in zip((17, 225, 550), LINES):
            draw.line((x, 43, x + 32, 43), colour, 3)
            draw.text((x + 43, 43), text, colour, font=FONT, anchor="lm")
        for j, (label, data) in enumerate(panels):
            panel(draw, 64 + j * 142, label, data, step)
        draw.text((16, 639), "Red: real short reading. White: not short. U: upright. R: rim alone. "
                  "-: neither. ?: no pose, restart on return.", INK, font=FONT)
        draw.text((16, 665), "Only the green forecast gets the preceding real reading. "
                  "Blue carries its own probability, not the observed result.", INK, font=FONT)
        frames.extend([image] * (5 if not controls and step == 5 else 1))
    save_gif(frames + [frames[-1]] * 8, out / f"exp357-{source}.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for controls in (False, True):
        film(args.out, controls)
