"""The flat (worlds/flat.json): the robot's home as a held-out test arena (issue 38). Loads it and draws it, to check it
against the floor plan:

    python -m spider.flat --png flat.png
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

FLAT = Path(__file__).resolve().parent.parent / "worlds" / "flat.json"


def load(path=FLAT):
    """The flat as saved: outline (the floor's edge, a polygon), walls (boxes inside it), doors (each a box that is a
    wall when closed), fixtures (built-in boxes), rooms."""
    return json.loads(Path(path).read_text())


def draw(flat, png, scale=100, closed=()):
    """flat drawn to png, scale pixels a metre; the doors named in closed drawn shut."""
    xs, ys = zip(*flat["outline"])
    left, bottom, margin = min(xs), min(ys), 0.3
    width, height = max(xs) - left + 2 * margin, max(ys) - bottom + 2 * margin
    image = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    pen = ImageDraw.Draw(image)

    def at(x, y):
        return (x - left + margin) * scale, (height - (y - bottom + margin)) * scale

    def box(b, fill):
        (x0, y0), (x1, y1) = at(b[0], b[3]), at(b[2], b[1])
        pen.rectangle((x0, y0, x1, y1), fill=fill)

    pen.rectangle((0, 0, *image.size), fill=(60, 60, 60))
    pen.polygon([at(x, y) for x, y in flat["outline"]], fill="white")
    for k in range(round(width) + 1):
        pen.line((*at(left + k, bottom - margin), *at(left + k, bottom + height)), fill=(225, 225, 225))
    for k in range(round(height) + 1):
        pen.line((*at(left - margin, bottom + k), *at(left + width, bottom + k)), fill=(225, 225, 225))
    for wall in flat["walls"]:
        box(wall, (60, 60, 60))
    for fixture in flat["fixtures"]:
        box(fixture["box"], (170, 150, 120))
    for door in flat["doors"]:
        box(door["box"], (60, 60, 60) if door["name"] in closed else (120, 200, 120))
    for room in flat["rooms"]:
        pen.text(at(*room["at"]), f"{room['name']}\n{room['area']} m2", fill="black", anchor="mm", align="center")
    image.save(png)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--png", default="flat.png")
    parser.add_argument("--scale", type=float, default=100, help="pixels a metre")
    parser.add_argument("--closed", nargs="*", default=(), help="doors drawn shut")
    args = parser.parse_args()
    draw(load(), args.png, args.scale, args.closed)


if __name__ == "__main__":
    main()
