"""Exp361. Show real reports and simulated probabilities, not photographs of the room."""
import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, sector_replay
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import forage2d
from spider.show import save_gif

EXCERPTS = (("a1", 2, 8), ("b2", 2, 6), ("b4", 4, 8), ("a3", 5, 9), ("a6", 2, 4))


def panel(frame, rows):
    image = Image.new("RGB", (875, 440), "white")
    d = ImageDraw.Draw(image)

    def text(x, y, value, colour=INK, anchor="lm"):
        d.text((x, y), value, colour, font=FONT, anchor=anchor)

    def chance(x, y, row, name, colour):
        p = float(row[name])
        d.rectangle((x, y - 6, x + 93, y + 6), FAINT)
        if p:
            d.rectangle((x, y - 6, x + round(93 * p), y + 6), colour)
        value = "<1%" if 0 < p < .01 else ">99%" if .99 < p < 1 else f"{p:.0%}"
        text(x + 139, y, value, colour, "rm")

    text(14, 18, f"Exp361   |   {frame['walk'].upper()}   |   Decision {frame['decision']}   |   "
         "Near: up to 70 cm     Repeat: near here twice in a row     Each: 512 simulated walks")
    for x, name in ((14, "Sector"), (93, "Robot"), (177, "Survey"), (257, "Each: near"), (416, "Rate: near"),
                    (575, "Repeat?"), (673, "Each: repeat")):
        text(x, 55, name)
    for i, k in enumerate(reversed(range(7))):
        y = 88 + 32 * i
        near, repeat = rows["near", k], rows["repeat", k]
        text(14, y, {0: "Left", 3: "Centre", 6: "Right"}.get(i, ""))
        value = float(frame[f"real{k}"])
        label = f"{100 * value:.0f} cm" if value < forage2d.WALL_REACH else "None"
        text(93, y, label, RED if int(near["actual"]) else INK)
        inside = int(near["inside"])
        text(177, y, "In" if inside else "Not all", GREEN if inside else INK)
        chance(257, y, near, "each", BLUE)
        chance(416, y, near, "rate", INK)
        yes = int(repeat["actual"])
        text(575, y, "Yes" if yes else "No", RED if yes else INK)
        chance(673, y, repeat, "each", BLUE)
    d.line((14, 305, 858, 305), INK)
    for i, (event, label) in enumerate((("broad", "At least four near"), ("blank", "All seven absent"))):
        y = 332 + i * 31
        row = rows[event, -1]
        text(14, y, label)
        text(177, y, "Yes" if int(row["actual"]) else "No")
        chance(257, y, row, "each", BLUE)
        chance(416, y, row, "rate", INK)
    text(14, 399, "In: lens and all nine rays in the survey to 70 cm now. This does not cover the full 2 m range.")
    text(14, 422, "Rate: other five pairs. Blue: model at measured poses, no earlier real readings. None is not clear.")
    return image


def film(out):
    frames = {(r["walk"], int(r["decision"])): r for r in guard_report.read(out / "frames.tsv")
              if r["setting"] == sector_replay.PRIMARY}
    forecasts = defaultdict(dict)
    for r in guard_report.read(out / "forecasts.tsv"):
        if r["setting"] == sector_replay.PRIMARY:
            forecasts[r["walk"], int(r["decision"])][r["event"], int(r["sector"])] = r
    pages = []
    for walk, first, last in EXCERPTS:
        for j in range(first, last + 1):
            key = walk, j
            page = panel(frames[key], forecasts[key])
            pages.extend([page] * (4 if j in (first, last) else 2))
    save_gif(pages, out / "exp361-sectors.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
