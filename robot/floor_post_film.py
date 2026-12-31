"""Exp372. Show one stationary probe under four combinations of leg and body motion."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import floor_post as post, floor_post_report as report, guard_report, joint_travel, leg_reach as reach
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

CASES = (("b4", 5, 1078), ("a3", 10, 430), ("a5", 1, 48), ("reset04", 2, 514))
SIZE = 264


def panel(title, colour, path, legs, site, pixel, scale):
    links, radii = legs
    contacts = 1000 * (reach.distances(links, radii, site[None])[:, 0] - reach.RADIUS)
    for k, (pose, gap) in enumerate(zip(path, contacts, strict=True)):
        frame = Image.new("RGB", (SIZE, SIZE + 76), "white")
        d = ImageDraw.Draw(frame)
        d.text((8, 3), title, font=FONT, fill=colour)
        d.rectangle((2, 25, SIZE - 3, SIZE + 25), fill=FAINT)
        for p in np.arange(-.8, .81, .1):
            u, v = pixel(np.array([p, p]))
            d.line((u, 25, u, SIZE + 25), fill="white")
            if 25 <= v <= SIZE + 25:
                d.line((2, v, SIZE - 3, v), fill="white")
        if k:
            d.line([pixel(p[:2]) for p in path[:k + 1]], fill=INK, width=2)
        body = np.array([[.10, 0.], [.05, .05], [-.10, .05], [-.10, -.05], [.05, -.05]])
        d.polygon([pixel(p) for p in body @ joint_travel.rotation(pose[2]).T + pose[:2]], outline=INK, width=2)
        for (a, b), radius in zip(links[k], radii, strict=True):
            d.line((pixel(a), pixel(b)), fill=colour, width=round(2 * scale * radius))
            for p in (a, b):
                d.circle(pixel(p), scale * radius, fill=colour)
        d.circle(pixel(site), scale * reach.RADIUS, fill=RED if gap <= 0 else "#f8c146", outline=INK)
        for y, label, value in ((30, "Gap now", gap), (51, "Least gap", contacts[:k + 1].min())):
            d.text((9, SIZE + y), f"{label}  {value:+.1f} mm", font=FONT, fill=RED if value <= 0 else INK)
        yield frame


def film(root, out, row, block, index):
    _, _, phone, simulated, angles = next(c for c in report.blocks(root, out, row) if c[0] == block)
    read, gait = angles["held"]
    site = post.SITES[index]
    views = []
    points = [site[None]]
    for title, colour, path, joints in (("Phone path + recorded legs", GREEN, phone[0], read),
                                        ("Model path + simulated legs", BLUE, simulated, gait),
                                        ("Phone path + simulated legs", BLUE, phone[0], gait),
                                        ("Model path + recorded legs", GREEN, simulated, read)):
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
    reference = reach.distances(*views[0][3], site[None])[:, 0] - reach.RADIUS
    pause = np.argmin(reference) if reference.min() <= 0 else np.argmin(reach.distances(*views[1][3], site[None]))
    frames = []
    for t, images in enumerate(zip(*panels, strict=True)):
        frame = Image.new("RGB", (SIZE * len(images), SIZE + 106), "white")
        for i, image in enumerate(images):
            frame.paste(image, (i * SIZE, 30))
        tick = block * reach.HZ + 1 + t
        label = f"Exp372   {row['walk'].upper()}   tick {tick}    |    Fixed virtual post, 5 cm across"
        ImageDraw.Draw(frame).text((9, 6), label + "    |    Grid 10 cm    |    Red: leg intersection, not force",
                                   font=FONT, fill=INK)
        frames.extend([frame] * (6 if t == pause else 1))
    save_gif(frames + [frames[-1]] * 9, out / f"exp372-{row['walk']}.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    coverage = {r["walk"]: r for r in guard_report.read(args.out / "coverage.tsv")}
    for walk, block, index in CASES:
        film(args.root, args.out, coverage[walk], block, index)
