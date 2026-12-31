"""Exp373. Show the fixed post, the predicted sweep and when each frozen margin covers it."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import floor_post as post, leg_reach as reach, margin_report, margin_trial as trial, motion_margin as margin
from robot.floor_post_film import SIZE, panel
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif


def film(case, index, moments, cuts, path):
    walk, block, _, phone, simulated, angles = case
    if index not in trial.eligible(angles):
        raise ValueError("post was too close at the start")
    site = post.SITES[index]
    read, gait = angles["held"]
    scores = margin.forecast(gait, simulated, moments, site[None])[:, 0]
    views, points = [], [site[None]]
    for title, colour, poses, joints in (("Phone path + recorded legs", GREEN, phone[0], read),
                                         ("Model path + simulated legs", BLUE, simulated, gait)):
        segments, radii = reach.links(joints)
        links = post.world(segments, poses)
        points.append(links.reshape(-1, 2))
        views.append((title, colour, poses, (links, radii)))
    coords = np.concatenate(points)
    centre = (coords.min(axis=0) + coords.max(axis=0)) / 2
    scale = (SIZE - 10) / (.06 + np.ptp(coords, axis=0).max())

    def pixel(p):
        return tuple(np.rint([SIZE / 2, 25 + SIZE / 2] - scale * (p - centre)[::-1]).astype(int))

    panels = [panel(*view, site, pixel, scale) for view in views]
    reference = reach.distances(*views[0][3], site[None])[:, 0] - reach.RADIUS
    pause = np.argmin(reference) if reference.min() <= post.EPS else np.argmin(scores[:, 3])
    frames = []
    x = SIZE * 2 + 10
    for t, images in enumerate(zip(*panels, strict=True)):
        frame = Image.new("RGB", (x + 270, SIZE + 106), "white")
        for i, image in enumerate(images):
            frame.paste(image, (i * SIZE, 30))
        d = ImageDraw.Draw(frame)
        tick = block * reach.HZ + 1 + t
        label = f"Exp373   {walk.upper()}   tick {tick}    |    Fixed virtual post, 5 cm across"
        d.text((9, 6), label + "    |    Grid 10 cm    |    Red: overlap, not force", font=FONT, fill=INK)
        d.text((x, 33), "Forecast through this tick", font=FONT, fill=INK)
        d.text((x, 62), "Warn if least score <= frozen cut", font=FONT, fill=INK)
        for i, method in enumerate(margin.METHODS):
            y = 94 + i * 51
            score = scores[:t + 1, i].min()
            alert = score <= cuts[i]
            d.rectangle((x, y, x + 255, y + 40), fill="#fff0dd" if alert else FAINT)
            d.text((x + 6, y + 12), method.capitalize(), font=FONT, fill=INK)
            d.text((x + 76, y + 12), f"{score:.3f} / {cuts[i]:.3f}", font=FONT, fill=INK)
            d.text((x + 207, y + 12), "Warn" if alert else "-", font=FONT, fill=RED if alert else INK)
        d.text((x, 310), "Fixed in mm, others in multiples", font=FONT, fill=INK)
        d.text((x, 332), "of estimated motion error.", font=FONT, fill=INK)
        frames.extend([frame] * (6 if t == pause else 1))
    save_gif(frames + [frames[-1]] * 9, path, 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("walk")
    parser.add_argument("block", type=int)
    parser.add_argument("site", type=int)
    args = parser.parse_args()
    case = next(c for c in trial.windows(args.root, {"test"}) if c[:2] == (args.walk, args.block))
    film(case, args.site, np.load(args.out / "moment.npy"), margin_report.limits(args.out)["none"],
         args.out / f"exp373-{args.walk}-{args.block}-{args.site}.gif")
