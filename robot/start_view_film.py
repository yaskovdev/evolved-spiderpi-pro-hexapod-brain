"""Exp316. Show the error of each real sighting against the overhead track, not a predicted walk."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import echo_poses, guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from robot.start_views import LAGS
from spider.landing import DISC
from spider.show import save_gif


def panel(draw, row, i, both):
    x, y = (i % 4) * 235 + 8, (i // 4) * 205 + 69
    cx, cy = x + 112, y + 102
    scale = 350
    draw.rectangle((x, y, x + 228, y + 198), fill=FAINT)
    draw.circle((cx, cy), scale * DISC, outline=GREEN, width=2)
    draw.circle((cx, cy), 2, fill=GREEN)
    draw.text((x + 9, y + 6), row["walk"].upper(), font=FONT, fill=INK)
    for j, colour in enumerate((BLUE, RED) if both else (BLUE,)):
        error = row[f"cm{j}"]
        note = "no frame" if j and not int(row["eligible"]) else "unseen"
        if error:
            u = cx + scale * float(row[f"x{j}"])
            v = cy - scale * float(row[f"y{j}"])
            if j:
                draw.circle((u, v), 7, outline=colour, width=2)
            else:
                draw.circle((u, v), 4, fill=colour)
            note = f"{float(error):.1f} cm"
        draw.text((x + 9 + j * 149, y + 176), note, fill=colour, font=FONT)
    if both and row["gap_cm"]:
        gap = float(row["gap_cm"])
        draw.text((x + 219, y + 6), f"pair gap {gap:.1f} cm", fill=INK, font=FONT, anchor="ra")


def film(out):
    rows = guard_report.read(out / "errors.tsv")
    frames = []
    for lag in LAGS:
        for height in echo_poses.HEIGHTS:
            part = [r for r in rows if float(r["lag"]) == lag and float(r["height"]) == height]
            for both in (False, True):
                image = Image.new("RGB", (949, 688), "white")
                draw = ImageDraw.Draw(image)
                label = "floor projection" if height == float("inf") else f"{height:g} m projection"
                draw.text((14, 9), f"Exp316    |    Real starts, before travel    |    Lag {lag:.2f} s    |    {label}",
                          fill=INK, font=FONT)
                draw.text((14, 37), "Green: measured disc, radius 12.5 cm", fill=GREEN, font=FONT)
                draw.text((305, 37), "Blue dot: first estimate", fill=BLUE, font=FONT)
                if both:
                    draw.text((491, 37), "Red ring: second estimate", fill=RED, font=FONT)
                draw.text((705, 37), "Gap: gyro only, no translation", fill=INK, font=FONT)
                for i, row in enumerate(part):
                    panel(draw, row, i, both)
                frames.extend([image] * (13 if both else 4))
    save_gif(frames, out / "exp316-views.gif", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
