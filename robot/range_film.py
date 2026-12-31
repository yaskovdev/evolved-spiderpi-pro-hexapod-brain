"""Exp398. Near and repeated reports for the same five excerpts as exp361."""
import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, range_forecast, sector_film, sector_replay
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import forage2d
from spider.show import save_gif


def panel(walk, j, previous, current, rows, scores):
    image = Image.new("RGB", (936, 448), "white")
    d = ImageDraw.Draw(image)

    def text(x, y, value, colour=INK, anchor="lm"):
        d.text((x, y), value, fill=colour, font=FONT, anchor=anchor)

    text(14, 20, f"Exp398   |   {walk.upper()}   |   Decisions {j - 1} to {j}   |   Seven sectors from left to right")
    text(922, 20, "Near: at most 70 cm     Repeat: near in both", anchor="rm")
    for y, label, frame in ((54, "Robot, before", previous), (80, "Robot, now", current)):
        text(14, y, label)
        for i, k in enumerate(reversed(range(7))):
            value = float(frame[f"real{k}"])
            x = 168 + i * 112
            label = f"{value * 100:.0f} cm" if value < forage2d.WALL_REACH else "None"
            text(x, y, label, RED if value <= sector_replay.NEAR else INK, "mm")

    for offset, event, label in ((0, "near", "Near now"), (465, "repeat", "Repeat")):
        text(offset + 14, 117, label)
        for i, k in enumerate(reversed(range(7))):
            x = offset + 122 + i * 48
            hit = int(rows[event, k]["actual"])
            text(x + 21, 117, "Yes" if hit else "No", RED if hit else INK, "mm")
        for r, method in enumerate(("native", "bounded", "tape", "block", "rate")):
            y = 148 + r * 34
            colour = BLUE if method == "bounded" else GREEN if method == "tape" else INK
            text(offset + 14, y, method.title(), colour)
            for i, k in enumerate(reversed(range(7))):
                x = offset + 122 + i * 48
                p = float(rows[event, k][method])
                d.rectangle((x, y + 8, x + 42, y + 12), FAINT)
                if p:
                    d.rectangle((x, y + 8, x + round(42 * p), y + 12), colour)
                value = "<1%" if 0 < p < .01 else ">99%" if .99 < p < 1 else f"{p:.0%}"
                text(x + 21, y - 3, value, colour, "mm")
    d.line((14, 317, 922, 317), INK)
    text(14, 340, "Energy score (lower is better)")
    for i, method in enumerate(range_forecast.MODELS):
        text(235 + i * 140, 340, f"{method.title()}  {scores[method]:.2f}")
    text(14, 371, "Native: simulated room. Noise: add bursts. Bounded: clip Noise at the camera limits, same warnings.")
    text(14, 398, "Tape: four-frame excerpts from the other five pairs. Block: add Tape to Native. Rate: other pairs.")
    text(14, 425, "512 draws per walk. None is a missing range, not clear floor. These are reports, not collisions.")
    return image


def film(reference, out):
    def nominal(path):
        return (r for r in guard_report.read(path) if r["setting"] == sector_replay.PRIMARY)

    frames = {(r["walk"], int(r["decision"])): r for r in nominal(reference / "frames.tsv")}
    rows, scores = defaultdict(dict), defaultdict(dict)
    for r in nominal(out / "forecasts.tsv"):
        rows[r["walk"], int(r["decision"])][r["event"], int(r["sector"])] = r
    for r in nominal(out / "transitions.tsv"):
        scores[r["walk"], int(r["decision"])][r["model"]] = float(r["energy"])
    pages = []
    for walk, first, last in sector_film.EXCERPTS:
        for j in range(first, last + 1):
            key = walk, j
            page = panel(walk, j, frames[walk, j - 1], frames[key], rows[key], scores[key])
            pages.extend([page] * (6 if j in (first, last) else 3))
    save_gif(pages, out / "exp398-reports.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="exp361 frames")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    film(args.reference, args.out)
