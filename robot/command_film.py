"""Exp400. Same exposures as exp398. Show the next command only, never a projected path."""
import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, sector_command, sector_film, sector_replay
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import forage2d
from spider.show import save_gif


def panel(walk, j, frames, actual, scores):
    image = Image.new("RGB", (906, 463), "white")
    d = ImageDraw.Draw(image)

    def text(x, y, value, colour=INK, anchor="lm"):
        d.text((x, y), value, font=FONT, fill=colour, anchor=anchor)

    arm = "Stock" if walk[0] == "a" else "Local aim + Narrow"
    text(14, 20, f"Exp400   |   {walk.upper()}   {arm}   |   Decisions {j - 1} to {j}")
    text(892, 20, "Recorded camera, left to right. Red: within 70 cm.", anchor="rm")
    for i, label in enumerate(("Previous", "Current")):
        y = 52 + i * 25
        text(14, y, label)
        for col, k in enumerate(reversed(range(7))):
            v = float(frames[walk, j - 1 + i][f"real{k}"])
            value = f"{v * 100:.0f} cm" if v < forage2d.WALL_REACH else "None"
            text(159 + 115 * col, y, value, RED if v <= sector_replay.NEAR else INK, "mm")
    d.rectangle((12, 99, 894, 130), FAINT)
    text(20, 114, "Next command with real reports:")
    for x, k in zip((303, 449, 610), ("turn", "forward", "side"), strict=True):
        text(x, 114, f"{k.title()}   {float(actual[k]):+.3f}")
    text(779, 114, "Lie down" if int(actual["rest"]) else "Stay up")
    text(14, 155, "Replace")
    for c, name in enumerate(("Current", "Previous", "Both", "Crossed")):
        text(194 + 169 * c, 155, name, anchor="mm")
    text(892, 155, "Both: error", anchor="rm")
    for i, name in enumerate(sector_command.MODELS):
        y = 185 + i * 32
        colour = BLUE if name == "bounded" else GREEN if name == "tape" else INK
        text(14, y, name.title(), colour)
        for c, mode in enumerate(sector_command.MODES):
            x = 121 + 169 * c
            p = float(scores[name, mode]["change"])
            d.rectangle((x, y - 5, x + 90, y + 5), FAINT)
            if p:
                d.rectangle((x, y - 5, x + round(p * 90), y + 5), colour)
            value = "<1%" if 0 < p < .01 else ">99%" if .99 < p < 1 else f"{p:.0%}"
            text(x + 144, y, value, colour, "rm")
        text(892, y, f"{float(scores[name, 'two']['error']):.3f}", colour, "rm")
    d.line((14, 365, 892, 365), INK)
    text(14, 387, "Bars: fraction of 128 draws changing a component by more than 0.10 or changing the request to lie.")
    text(14, 415, "Crossed: same views, different pairing. Error: mean largest component difference for Both.")
    text(14, 442, "The earlier action is always the one actually sent. No new trajectory, contact or landing observed.")
    return image


def film(reference, out):
    frames = {(r["walk"], int(r["decision"])): r for r in guard_report.read(reference / "frames.tsv")
              if r["setting"] == sector_replay.PRIMARY}
    actual = {(r["walk"], int(r["decision"])): r for r in guard_report.read(out / "checks.tsv")
              if r["clock"] == "middle"}
    scores = defaultdict(dict)
    for r in guard_report.read(out / "scores.tsv"):
        scores[r["walk"], int(r["decision"])][r["model"], r["mode"]] = r
    pages = []
    for walk, first, last in sector_film.EXCERPTS:
        for j in range(first, last + 1):
            key = walk, j
            page = panel(walk, j, frames, actual[key], scores[key])
            pages.extend([page] * (6 if j in (first, last) else 3))
    save_gif(pages, out / "exp400-commands.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="exp361 frames")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    film(args.reference, args.out)
