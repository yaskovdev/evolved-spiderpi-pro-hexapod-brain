"""Exp385. Pair the reference and predicted sweep of a virtual point 40 cm ahead of the sonar."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import side_view as view
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

SIZE = 306


def film(out, key, side, phone, paths):
    views = {name: paths[name] for name in ("gait", "turn", "elapsed")}
    points = np.concatenate([xy for p in (phone[0], *views.values()) for xy in (p[:, :2], view.project(p))])
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    scale = (SIZE - 38) / max(.6, np.ptp(points, axis=0).max())
    frames = []
    for k in range(len(phone[0])):
        frame = Image.new("RGB", (3 * SIZE, SIZE + 116), "white")
        d = ImageDraw.Draw(frame)

        def text(x, y, message, colour=INK):
            d.text((x, y), message, fill=colour, font=FONT)

        sec = max(k - 1, 0) // view.HZ
        stamp = key["start"] + k / view.HZ
        text(10, 5, f"Exp385   {key['walk'].upper()}   {stamp:5.2f} s    |    Mean side command {side[sec]:+.2f}")
        text(410, 5, "Phone", GREEN)
        text(464, 5, "Prediction", BLUE)
        text(555, 5, "Circles: virtual point at 40 cm, not a detection")
        for column, (name, path) in enumerate(views.items()):
            left = column * SIZE
            centre = np.array([left + SIZE / 2, 54 + SIZE / 2])

            def pixel(p):
                return tuple(np.rint(centre - (p - middle)[::-1] * scale).astype(int))

            text(left + 10, 30, name.title())
            d.rectangle((left + 3, 54, left + SIZE - 3, SIZE + 54), fill=FAINT)
            for v in np.arange(-1.2, 1.21, .10):
                x, y = pixel(np.array([v, v]))
                if left + 4 < x < left + SIZE - 4:
                    d.line((x, 54, x, 54 + SIZE), fill="white")
                if 54 < y < 54 + SIZE:
                    d.line((left + 3, y, left + SIZE - 3, y), fill="white")
            for p, colour, radius in ((phone[0], GREEN, 7), (path, BLUE, 4)):
                origin = view.project(p, 0.)
                spot = view.project(p)
                if k:
                    for line in (p[:, :2], spot):
                        d.line([pixel(x) for x in line[:k + 1]], fill=colour, width=2)
                d.line((pixel(p[k, :2]), pixel(origin[k])), fill=colour, width=4)
                d.line((pixel(origin[k]), pixel(spot[k])), fill=colour)
                d.circle(pixel(spot[k]), radius, outline=colour, width=2)
            error = np.linalg.norm(view.project(path)[k] - view.project(phone[0])[k])
            text(left + 10, SIZE + 58, f"Point error {100 * error:.1f} cm", RED if error > view.HALF else INK)
        text(10, SIZE + 88, "Start facing up   |   Grid 10 cm   |   Thick line: centre to sonar   |   Pauses at 5 Hz")
        frames.extend([frame] * (4 if k % 5 == 0 else 1))
    save_gif(frames + [frames[-1]] * 12, out / f"exp385-{key['walk']}-{key['start']}-{key['kind']}.gif", 12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cases", nargs="*", help="additional one-second steps, WALK:START")
    args = parser.parse_args()
    wanted = set(args.cases)
    for case in view.samples(args.root):
        key = case[0]
        label = f"{key['walk']}:{key['start']}"
        if key["kind"] == "switch":
            film(args.out, *case)
        elif label in wanted:
            film(args.out, *case)
            wanted.remove(label)
    if wanted:
        parser.error(f"missing windows: {sorted(wanted)}")
