"""Exp371. Show a body-fixed cylinder against measured and replayed leg positions, not a real obstacle."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import leg_reach as reach
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import model
from spider.show import save_gif

CASES = (("a1", 4, 590), ("b5", 2, 282), ("a4", 2, 544), ("reset02b", 5, 265))
WIDTH, SCALE = 314, 400


def panel(angles, name, colour, post):
    paths, radii = reach.links(angles)
    gaps = 1000 * (reach.distances(paths, radii, post[None])[:, 0] - reach.RADIUS)

    def pixel(p):
        return tuple(np.rint([WIDTH / 2, 183] - SCALE * p[::-1]).astype(int))

    for t, (pose, gap) in enumerate(zip(paths, gaps, strict=True)):
        face = Image.new("RGB", (WIDTH, 389), "white")
        d = ImageDraw.Draw(face)
        d.text((9, 5), name, fill=colour, font=FONT)
        d.rectangle((3, 29, WIDTH - 4, 337), fill=FAINT)
        for k in range(-3, 4):
            x, y = pixel(np.array([k, k]) / 10)
            d.line((x, 29, x, 337), fill="white")
            d.line((3, y, WIDTH - 4, y), fill="white")
        d.rectangle((127, 137, 187, 229), outline=INK, width=2)
        d.polygon([(151, 151), (157, 142), (163, 151)], fill=INK)
        for (a, b), radius in zip(pose, radii, strict=True):
            d.line((pixel(a), pixel(b)), fill=colour, width=round(2 * SCALE * radius))
            for p in (a, b):
                d.circle(pixel(p), radius * SCALE, fill=colour)
        d.circle(pixel(post), SCALE * reach.RADIUS, fill="#f8c146" if gap > 0 else RED, outline=INK, width=2)
        for y, label, value in ((343, "Gap now", gap), (364, "Minimum so far", min(gaps[:t + 1]))):
            d.text((10, y), f"{label}  {value:+.1f} mm", font=FONT, fill=RED if value <= 0 else INK)
        yield face


def film(out, walk, block, index):
    start = block * reach.HZ
    select = slice(start, start + reach.HZ)
    with np.load(out / f"{walk}.npz") as z:
        read = reach.reconstruct(z["read"])["held"][select]
        gait = reach.reconstruct(reach.readings(z["gait"]))["held"][select]
    stand = np.tile(np.ravel(model.stand_pose()), (reach.HZ, 1))
    post = reach.POSTS[index]
    views = (panel(read, "Recorded joints", GREEN, post), panel(gait, "Simulated gait", BLUE, post),
             panel(stand, "Fixed stand", INK, post))
    frames = []
    pause = np.argmax(reach.probes(gait)[1][:, index] - reach.probes(read)[1][:, index])
    for t, images in enumerate(zip(*views, strict=True)):
        image = Image.new("RGB", (WIDTH * 3, 418), "white")
        for i, view in enumerate(images):
            image.paste(view, (i * WIDTH, 29))
        top = f"Exp371   {walk.upper()}   tick {start + t + 1}    |    Virtual post, 5 cm across, fixed to body axes"
        ImageDraw.Draw(image).text((9, 5), top + "    |    Grid 10 cm    |    Red: intersection, not force",
                                   font=FONT, fill=INK)
        frames.extend([image] * (6 if t == pause else 1))
    save_gif(frames + [frames[-1]] * 8, out / f"exp371-{walk}.gif", 7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for case in CASES:
        film(args.out, *case)
