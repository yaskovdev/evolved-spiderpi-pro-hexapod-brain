"""Exp386. Show the same virtual post before and after the raised-leg calibration."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import air_report, floor_post as post, guard_report, leg_reach as reach
from robot.floor_post_film import SIZE, panel
from robot.local_film import BLUE, FONT, GREEN, INK
from spider.show import save_gif


def film(root, out, row, block, index):
    _, _, phone, current, fitted, shapes = next(c for c in air_report.blocks(root, out, row) if c[0] == block)
    site = post.SITES[index]
    views = []
    points = [site[None]]
    for title, colour, path, joints in zip(("Phone + measured joints", "Current", "Air fit"),
                                           (GREEN, BLUE, BLUE), (phone[0], current, fitted),
                                           shapes["held"], strict=True):
        segments, radii = reach.links(joints)
        links = post.world(segments, path)
        points.append(links.reshape(-1, 2))
        views.append((title, colour, path, (links, radii)))
    coords = np.concatenate(points)
    centre = (coords.min(axis=0) + coords.max(axis=0)) / 2
    scale = (SIZE - 10) / (.06 + np.ptp(coords, axis=0).max())

    def pixel(p):
        return tuple(np.rint([SIZE / 2, 25 + SIZE / 2] - scale * (p - centre)[::-1]).astype(int))

    panels = [panel(*view, site, pixel, scale) for view in views]
    pause = np.argmin(reach.distances(*views[0][3], site[None]))
    frames = []
    for t, images in enumerate(zip(*panels, strict=True)):
        frame = Image.new("RGB", (SIZE * len(images), SIZE + 106), "white")
        for i, image in enumerate(images):
            frame.paste(image, (i * SIZE, 30))
        tick = block * reach.HZ + 1 + t
        label = f"Exp386   {row['walk'].upper()}   tick {tick}    |    Virtual 5 cm post    |    Grid 10 cm"
        ImageDraw.Draw(frame).text((9, 6), label + "    |    Red: overlap, not force", font=FONT, fill=INK)
        frames.extend([frame] * (6 if t == pause else 1))
    save_gif(frames + [frames[-1]] * 9, out / f"exp386-{row['walk']}-{block}-{index}.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cases", nargs="+", help="WALK:BLOCK:SITE")
    args = parser.parse_args()
    coverage = {r["walk"]: r for r in guard_report.read(args.root / "exp372/coverage.tsv")}
    for case in args.cases:
        walk, block, index = case.split(":")
        film(args.root, args.out, coverage[walk], int(block), int(index))
