"""Exp333. Exp297's public floor films and decision-time estimates in the robot's own axes."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import landing
from spider.show import save_gif


def panel(source, rows, *, experiment=333, method="one", label="Joint", base="last"):
    walk = rows[0]["walk"]
    left = 448 if walk[0] == "b" else 0
    for row in rows:
        t = float(row["time"])
        source.seek(round(4 * t))
        image = Image.new("RGB", (990, 304), "white")
        image.paste(source.crop((left, 0, left + 448, 299)), (0, 0))
        d = ImageDraw.Draw(image)
        d.rectangle((452, 4, 748, 300), fill=FAINT)
        points = {k: (float(row[k + "_x"]), float(row[k + "_y"])) for k in ("actual", base, method)
                  if row[k + "_x"]}
        radius = max(55., max((abs(c) for p in points.values() for c in p), default=0.) + 16.)
        scale = 146 / radius
        for j in range(-int(radius // 10), int(radius // 10) + 1):
            h = j * scale * 10
            d.line((600 + h, 4, 600 + h, 300), fill="white")
            d.line((452, 152 + h, 748, 152 + h), fill="white")
        dx, dy = landing.BELLY * scale * 100
        d.rectangle((600 - dy, 152 - dx, 600 + dy, 152 + dx), outline=INK, width=2)
        d.polygon([(595, 152 - dx), (605, 152 - dx), (600, 146 - dx)], fill=INK)
        for k, (x, y) in points.items():
            u, v = 600 - scale * y, 152 - scale * x
            if k == "actual":
                d.circle((u, v), 100 * landing.DISC * scale, outline=GREEN, width=3)
                d.circle((u, v), 2, fill=GREEN)
            if k == base:
                d.line((u - 6, v - 6, u + 6, v + 6), fill=RED, width=3)
                d.line((u - 6, v + 6, u + 6, v - 6), fill=RED, width=3)
            if k == method:
                d.circle((u, v), 5, fill=BLUE)

        def text(y, message, color=INK):
            d.text((759, y), message, font=FONT, fill=color)

        text(7, f"Exp{experiment}   |   {walk.upper()}    {t:.2f} s")
        text(32, "Body forward up, grid 10 cm")
        text(52, "Box: belly before lowering")
        text(81, "Mat: phone" if "actual" in points else "No paired reference", GREEN if "actual" in points else INK)
        for k, y, title, color in ((base, 104, "X  " + base.title(), RED), (method, 126, "Dot  " + label, BLUE)):
            if k in points:
                error = f"   error {float(row[k + '_cm']):.1f} cm" if k + "_cm" in row and row[k + "_cm"] else ""
                text(y, title + error, color)
        if row["age"]:
            text(158, "Mat seen now" if int(row["seen"]) else f"Blind for {float(row['age']):.2f} s")
            if method + "_prob" in row:
                text(181, f"{label} P(overlap) {float(row[method + '_prob']):.0%}", BLUE)
            else:
                text(181, f"{label} overlap {float(row[method + '_overlap']):+.1f} cm", BLUE)
        else:
            text(158, "No sighting yet")
        if row["overlap_cm"]:
            value = float(row["overlap_cm"])
            text(204, f"Phone overlap {value:+.1f} cm", GREEN if value >= 0. else RED)
        if int(row["selected"]):
            text(238, "Scored decision", BLUE)
        text(274, "Recorded, not a new stop")
        yield image


def render(out, walk, rows, *, experiment=333, **options):
    with Image.open(f"films/exp297-pair{walk[1:]}.gif") as pair:
        frames = []
        for row, frame in zip(rows, panel(pair, rows, experiment=experiment, **options), strict=True):
            frames.extend([frame] * (4 if int(row["selected"]) else 1))
    save_gif(frames + [frames[-1]] * 2, out / f"exp{experiment}-{walk}.gif", 2)


def film(out, walk):
    rows = [r for r in guard_report.read(out / "histories.tsv") if r["clock"] == "middle" and
            float(r["shift"]) == 0. and r["height"] == "inf" and r["walk"] == walk]
    render(out, walk, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("walks", nargs="+")
    args = parser.parse_args()
    for walk in args.walks:
        film(args.out, walk)
