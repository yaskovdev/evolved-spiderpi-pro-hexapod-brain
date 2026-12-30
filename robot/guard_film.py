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


def commands(directory, memory=False, selective=False):
    with (directory / "recorded.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    checks = (("echo_", "Echo", BLUE), ("full_", "Full", GREEN))
    if memory:
        checks = (("full_", "Full", BLUE), ("long_", "Long", GREEN), ("span_", "Span", RED))
    if selective:
        checks = (("full_", "Full", BLUE), ("narrow_", "Narrow", GREEN), ("outside_", "Outside", RED))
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
            for j, (key, title, colour) in enumerate((("", "Recorded", INK), *checks)):
                y = 112 + 28 * j
                d.text((458, y), title, fill=colour, font=FONT)
                for k, field in enumerate(("forward", "side")):
                    d.text((590 + k * 86, y), f"{float(r[key + field]):+.2f}", fill=colour, font=FONT)
            d.text((458, 222), f"Turn unchanged: {float(r['turn']):+.2f}", font=FONT, fill=INK)
            d.text((458, 246), "Positive side means left.", font=FONT, fill=INK)
            d.text((458, 269), "Zero forward can still mean a side step.", font=FONT, fill=INK)
            if memory or selective:
                changed = [name for key, name, _ in checks if int(r[key + "changed"])]
                d.text((458, 318), "Changed: " + (", ".join(changed) or "none"), fill=INK, font=FONT)
            elif int(r["full_changed"]):
                d.text((458, 318), "Full check changes this command", fill=GREEN, font=FONT)
            frames.extend([image] * (7 if round(float(r["time"])) == time else 2))
    number = 287 if selective else 285 if memory else 280
    save_gif(frames, directory / f"exp{number}-recorded.gif", 4)


def compare(sources, i, caption, output):
    tracks = []
    for path, label in sources:
        with np.load(path) as data:
            track = {k: data[k][i] if k in ("posts", "radii", "memory", "start") else data[k][:, i] for k in data.files}
        if tracks:
            for k in ("posts", "radii", "memory"):
                np.testing.assert_array_equal(track[k], tracks[0][0][k])
        tracks.append((track, label))
    frames = []
    for t in range(mat_return.LIMIT):
        image = Image.new("RGB", (936, 411), "white")
        d = ImageDraw.Draw(image)
        d.text((11, 8), f"{caption}    |    {t} s    |    Black: post    Blue: belly and legs",
               font=FONT, fill=INK)
        for j, (track, name) in enumerate(tracks):
            title = name
            if "supplied" in track and track["supplied"][t]:
                title += " + post"
            if "down" in track and not track["asleep"][t]:
                walls = np.isfinite(track["walls"][t, 0])
                if "second" in track and track["second"][t]:
                    title += " / down 2" if track["down"][t] else " / pause 2"
                elif "held" in track and track["held"][t]:
                    title += " / carried"
                elif track["down"][t]:
                    title += " / down + front" if walls else " / down"
                elif not walls:
                    title += " / moving camera"
            elif track["changed"][t]:
                title += "   |   Changed step"
            posts = list(zip(track["posts"], track["radii"]))
            image.paste(panel(track, t, title, posts=posts), (6 + 310 * j, 35))
            pushed = track["push"][:t + 1].sum()
            detail = f"Contact through this step: {pushed:.1f} s"
            if "loss" in track:
                detail = f"Contact: {pushed:.1f} s     Lost: {100 * track['loss'][t]:.1f} cm"
            if "correction" in track:
                change = 100 * track["correction"][:t + 1].sum()
                detail = f"Contact {pushed:.1f} s   Slip {100 * track['loss'][t]:.0f} cm   Fix {change:.0f} cm"
            d.text((15 + j * 310, 363), detail, fill=RED if pushed > 0 else GREEN, font=FONT)
        d.text((15, 388), "Green disc: mat      Red cross: target      Red leg outline: contact during this step",
               font=FONT, fill=INK)
        frames.append(image)
        if all(r["asleep"][t] for r, _ in tracks):
            break
    save_gif(frames + [frames[-1]] * 12, output, 4)


def approach(directory, layout, seed, legacy=None, memory=False, selective=False):
    if selective:
        panels = [(directory / f"{layout}-{key}.npz", name) for key, name in (
            ("full", "2.1 s"), ("narrow", "Narrow"), ("outside", "Outside"))]
        compare(panels, guard_return.SELECTIVE_SEEDS.index(seed), f"Seed {seed}    |    {layout}",
                directory / f"exp287-{layout}-{seed}.gif")
        return
    if memory:
        panels = [(directory / f"{layout}-{key}.npz", name) for key, name in (
            ("full", "2.1 s"), ("long", "6.1 s"), ("span", "6.1 s + bounds"))]
        compare(panels, guard_return.MEMORY_SEEDS.index(seed), f"Seed {seed}    |    {layout}",
                directory / f"exp285-{layout}-{seed}.gif")
        return
    panels = [(directory / f"{layout}-{key}.npz", name)
              for key, name in zip(guard_return.ARMS, ("No check", "Echo only", "Full check"), strict=True)]
    if legacy is not None:
        panels[1] = (legacy / f"{layout}-full.npz", "Legacy check")
        panels[2] = (panels[2][0], "One lens check")
    prefix = "exp283" if legacy is not None else "exp280"
    compare(panels, guard_return.SEEDS.index(seed), f"Seed {seed}    |    {layout}",
            directory / f"{prefix}-{layout}-{seed}.gif")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("layout", nargs="?", choices=guard_return.LAYOUTS)
    parser.add_argument("seeds", nargs="*", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--legacy", type=Path)
    modes.add_argument("--memory", action="store_true")
    modes.add_argument("--selective", action="store_true")
    args = parser.parse_args()
    if args.layout is None:
        commands(args.directory, args.memory, args.selective)
    for seed in args.seeds:
        approach(args.directory, args.layout, seed, args.legacy, args.memory, args.selective)
