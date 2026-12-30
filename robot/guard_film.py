"""Exp280: recorded command substitutions and paired closed-loop trials, from the scored data."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from robot.mat_replay import CAPTURES
from robot.near_report import panel
from spider import guard_return, mat_return
from spider.show import save_gif


def commands(directory):
    with (directory / "recorded.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    frames = []
    for w, time in ((3, 63), (4, 109), (4, 137), (7, 15), (7, 63), (5, 112)):
        for r in rows:
            if int(r["walk"]) != w or abs(round(float(r["time"])) - time) > 2:
                continue
            image = Image.new("RGB", (780, 371), "white")
            d = ImageDraw.Draw(image)
            d.text((10, 7), f"Walk {w}    |    {r['time']} s    |    Same recorded view, not a new walk",
                   font=FONT, fill=INK)
            with Image.open(CAPTURES / f"frames{w}" / r["frame"]) as raw:
                image.paste(raw.resize((432, 324)), (7, 33))
            d.rectangle((447, 33, 773, 356), fill=FAINT)
            message = f"Echo {float(r['reading']):.2f} m" if float(r["reading"]) < 4 else "No echo"
            if int(r["blind"]):
                message += "    |    Three clipped sectors"
            if int(r["stalled"]):
                message += "    |    Stall flag"
            d.text((458, 46), message, fill=RED if int(r["blind"]) or int(r["stalled"]) else INK, font=FONT)
            d.text((458, 82), "Command", fill=INK, font=FONT)
            d.text((590, 82), "Forward       Left", fill=INK, font=FONT)
            for j, (key, title, colour) in enumerate((("", "Recorded", INK), ("echo_", "Echo", BLUE),
                                                     ("full_", "Full", GREEN))):
                y = 112 + 28 * j
                d.text((458, y), title, fill=colour, font=FONT)
                for k, field in enumerate(("forward", "side")):
                    d.text((590 + k * 86, y), f"{float(r[key + field]):+.2f}", fill=colour, font=FONT)
            d.text((458, 211), f"Turn unchanged: {float(r['turn']):+.2f}", font=FONT, fill=INK)
            d.text((458, 246), "Positive side means left.", font=FONT, fill=INK)
            d.text((458, 269), "Zero forward can still mean a side step.", font=FONT, fill=INK)
            if int(r["full_changed"]):
                d.text((458, 318), "Full check changes this command", fill=GREEN, font=FONT)
            frames.extend([image] * (7 if round(float(r["time"])) == time else 2))
    save_gif(frames, directory / "exp280-recorded.gif", 4)


def approach(directory, layout, seed):
    i = guard_return.SEEDS.index(seed)
    tracks = {}
    for arm in guard_return.ARMS:
        with np.load(directory / f"{layout}-{arm}.npz") as data:
            tracks[arm] = {k: data[k][i] if k in ("posts", "radii", "memory") else data[k][:, i] for k in data.files}
    frames = []
    for t in range(mat_return.LIMIT):
        image = Image.new("RGB", (936, 411), "white")
        d = ImageDraw.Draw(image)
        d.text((11, 8), f"Seed {seed}    |    {layout}    |    {t} s    |    Black: post    Blue: belly and legs",
               font=FONT, fill=INK)
        for j, (arm, track) in enumerate(tracks.items()):
            name = {"plain": "No check", "echo": "Echo only", "full": "Full check"}[arm]
            title = name + ("   |   Changed step" if track["changed"][t] else "")
            posts = list(zip(track["posts"], track["radii"]))
            image.paste(panel(track, t, title, posts=posts), (6 + 310 * j, 35))
            pushed = track["push"][:t + 1].sum()
            d.text((15 + j * 310, 363), f"Contact through this step: {pushed:.1f} s",
                   fill=RED if pushed > 0 else GREEN, font=FONT)
        d.text((15, 388), "Green disc: mat      Red cross: target      Red leg outline: contact during this step",
               font=FONT, fill=INK)
        frames.append(image)
        if all(r["asleep"][t] for r in tracks.values()):
            break
    save_gif(frames + [frames[-1]] * 12, directory / f"exp280-{layout}-{seed}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("layout", nargs="?", choices=guard_return.LAYOUTS)
    parser.add_argument("seeds", nargs="*", type=int)
    args = parser.parse_args()
    if args.layout is None:
        commands(args.directory)
    for seed in args.seeds:
        approach(args.directory, args.layout, seed)
