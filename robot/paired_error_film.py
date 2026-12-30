"""Exp342. Position errors of the recorded pairs and the forecast range of their midpoint error."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, paired_error
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.landing import DISC
from spider.show import save_gif

TITLES = dict(step="Before the first step   |   10 pairs in 12 walks   |   Phone reference",
              hold="Treading in place   |   11 pairs in 16 films   |   Tape and gyro, nominal positions",
              walk="After the first command   |   6 pairs with references in 12 walks   |   Phone reference")


def panel(d, i, pair, stage):
    r = pair["share"]
    x, y = 8 + i % 4 * 256, 76 + i // 4 * 244
    cx, cy = x + 124, y + 93
    d.rectangle((x, y, x + 249, y + 237), fill=FAINT)
    d.text((x + 9, y + 5), r["name"].removeprefix("disc-").upper(), fill=INK, font=FONT)
    if not int(r["visible"]):
        d.text((x + 239, y + 5), "Inside near cut", fill=RED, font=FONT, anchor="ra")
    d.circle((cx, cy), 280 * DISC, outline=GREEN, width=2)
    d.circle((cx, cy), 2, fill=GREEN)
    a, b = [(cx + 2.8 * float(r[f"x{j}"]), cy - 2.8 * float(r[f"y{j}"])) for j in range(2)]
    d.circle(a, 4, fill=BLUE)
    if not stage:
        return
    d.line([a, b], fill=BLUE, width=2)
    d.circle(b, 7, outline=BLUE, width=2)
    d.text((x + 9, y + 168), f"Gap {float(r['gap']):.1f} cm", fill=BLUE, font=FONT)
    if stage == 1:
        return
    d.circle(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), 3, fill=RED)
    miss = float(r["miss"])
    d.text((x + 239, y + 168), f"Miss {miss:.1f} cm", fill=RED, font=FONT, anchor="ra")
    for j, model in enumerate(("fresh", "share")):
        left, top = x + 62, y + 201 + j * 20
        low, high = (float(pair[model][k]) for k in ("miss_low", "miss_high"))
        d.text((x + 9, top), model.title(), font=FONT, fill=INK, anchor="lm")
        d.line((left, top, left + 174, top), fill="white", width=3)
        d.line((left + 5.8 * low, top, left + 5.8 * high, top), fill=INK, width=4)
        d.circle((left + 5.8 * miss, top), 4, fill=RED)


def film(out):
    groups = {k: {} for k in TITLES}
    for r in guard_report.read(out / "scores.tsv"):
        if r["setting"] == paired_error.PRIMARY[r["kind"]] and not r["reason"]:
            groups[r["kind"]].setdefault(r["name"], {})[r["model"]] = r
    frames = []
    for name, groups_by_name in groups.items():
        for stage in range(3):
            image = Image.new("RGB", (1033, 812), "white")
            d = ImageDraw.Draw(image)
            d.text((14, 6), f"Exp342   |   {TITLES[name]}", fill=INK, font=FONT)
            d.text((14, 28), "Reference disc (R 12.5 cm)", fill=GREEN, font=FONT)
            d.text((244, 28), "First estimate (dot), second (ring)", fill=BLUE, font=FONT)
            d.text((535, 28), "Midpoint and its distance from the reference centre", fill=RED, font=FONT)
            d.text((14, 50), "Dark lines: predicted central 90% of miss distance, on a 0 to 30 cm scale."
                   "   Fresh: independent noise.   Share: 90% shared variance.", fill=INK, font=FONT)
            for i, pair in enumerate(groups_by_name.values()):
                panel(d, i, pair, stage)
            frames.extend([image] * (5, 6, 22)[stage])
    save_gif(frames, out / "exp342-pairs.gif", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
