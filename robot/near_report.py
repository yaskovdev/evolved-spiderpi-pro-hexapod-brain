"""Exp277: paired returns and camera interventions. Read the actual saved tracks, not a new random batch."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from robot.mat_replay import write
from spider import forage2d, mat_return, world2d
from spider.landing import BELLY, DISC, overlap
from spider.near_view import ARMS, BATCH, BATCHES, FIRST
from spider.show import save_gif


def report(directory):
    n = BATCHES * BATCH
    samples = {(s, a): [] for s in (0, 1) for a in ARMS}
    for first in range(FIRST, FIRST + n, BATCH):
        with (directory / f"{first}.tsv").open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                samples[int(r["slip"]), r["arm"]].append(r)
    summary, contrasts = [], []
    draws = np.random.default_rng(277).integers(n, size=(10000, n), dtype=np.int32)
    for slip in (0, 1):
        scores = {}
        for arm in ARMS:
            rows = samples[slip, arm]
            if [int(r["seed"]) for r in rows] != list(range(FIRST, FIRST + n)):
                raise ValueError(f"incomplete or unordered seeds: {slip} {arm}")
            seen = np.array([bool(r["first"]) for r in rows])
            scores[arm] = {k: np.array([float(r[k]) for r in rows])
                           for k in ("reached", "belly", "pad15", "pad3", "energy", "charged")}
            stop = np.array([int(r["stop"]) for r in rows])
            if arm == "P":
                stops = stop
            elif arm != "L":
                np.testing.assert_array_equal(stop, stops)
            for group, mask in (("all", np.ones(n, bool)), ("saw", seen), ("stopped", stop >= 0)):
                if not mask.any():
                    continue
                times = [int(r["lay"]) for r, ok in zip(rows, mask) if ok and r["lay"]]
                row = dict(slip=slip, arm=arm, group=group, n=int(mask.sum()), seen=int(seen[mask].sum()),
                           stop=int((stop[mask] >= 0).sum()), lay=len(times), median_s=np.median(times),
                           more=sum(int(r["new"]) > 0 for r, ok in zip(rows, mask) if ok))
                for k, values in scores[arm].items():
                    row[k] = values[mask].mean() if k == "energy" else int(values[mask].sum())
                summary.append(row)
                if group == "all":
                    print(slip, arm, *(row[k] for k in ("seen", "stop", "more", "lay", "belly", "pad15", "pad3")),
                          round(row["energy"], 5))
        for arm, base in (("M", "P"), ("M", "L"), ("D", "L"), ("D", "M"), ("D", "C"), ("D45", "M"), ("D55", "M")):
            for k in ("belly", "pad3", "energy"):
                diff = scores[arm][k] - scores[base][k]
                lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
                contrasts.append(dict(slip=slip, arm=arm, base=base, metric=k, mean=diff.mean(), lo=lo, hi=hi,
                                      better=(diff > 0).sum(), worse=(diff < 0).sum()))
    write(directory / "summary.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def panel(track, t, title, *, posts=()):
    """Show the approach in fixed axes at the mat. Draw the body and the disc to scale."""
    image = Image.new("RGB", (304, 317), FAINT)
    d = ImageDraw.Draw(image)
    p, h = track["pos"][t], track["yaw"][t]
    mat = np.array([3., 0.])
    centre = 0.5 * (p + mat)
    scale = min(210., 219 / max(0.1, np.linalg.norm(p - mat)))

    def xy(point):
        x, y = point - centre
        return 152 + x * scale, 151 - y * scale

    for q, radius in posts:
        if radius > 0:
            d.circle(xy(q), max(2, radius * scale), fill=INK)
    if t:
        d.line([xy(q) for q in track["pos"][:t + 1]], "#91b7d9", 2)
    d.circle(xy(mat), DISC * scale, fill="#a8e5d4", outline=GREEN, width=2)
    if "push" in track:
        d.circle(xy(p), world2d.RADIUS * scale, outline=RED if track["push"][t] else BLUE, width=2)
    c, s = math.cos(h), math.sin(h)
    rotation = np.array([[c, -s], [s, c]])
    corners = [xy(p + rotation @ (BELLY * sign)) for sign in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    d.line(corners + [corners[0]], BLUE, 3)
    d.line((xy(p), xy(p + rotation[:, 0] * BELLY[0])), BLUE, 3)
    distance = 100 * np.linalg.norm(mat - p)
    asleep, saw = track["asleep"][t], track["seen"][t]
    text = "Fresh view" if saw else "No measurement"
    if not asleep:
        x, y = xy(track["target"][t])
        d.line((x - 6, y, x + 6, y), RED, 2)
        d.line((x, y - 6, x, y + 6), RED, 2)
        if "start" in track and 0 <= track["start"] <= t < track["start"] + 2:
            text = "Pause: " + text.lower()
    else:
        text = "Down: overlap" if overlap(rotation.T @ (mat - p)) >= 0 else "Down: miss"
    d.rectangle((0, 0, 304, 29), FAINT)
    d.rectangle((0, 270, 304, 317), FAINT)
    d.text((9, 7), title, fill=INK, font=FONT)
    d.text((9, 276), text, fill=GREEN if saw else INK, font=FONT)
    d.text((9, 296), f"Centres {distance:.0f} cm", fill=INK, font=FONT)
    d.line((232, 303, 232 + 0.25 * scale, 303), INK, 2)
    d.text((230, 281), "25 cm", fill=INK, font=FONT)
    return image


def film(directory, seed, slip):
    batch, i = divmod(seed - FIRST, BATCH)
    first = FIRST + batch * BATCH
    tracks = {}
    for arm in ("L", "M", "D"):
        with np.load(directory / f"{first}-{slip}-{arm}.npz") as data:
            tracks[arm] = {k: data[k][i] if k in ("memory", "start") else data[k][:, i] for k in data.files}
    frames = []
    for t in range(mat_return.LIMIT):
        image = Image.new("RGB", (936, 391), "white")
        d = ImageDraw.Draw(image)
        d.text((10, 8), f"Seed {seed}   |   {'Slippery patch' if slip else 'Free walking'}   |   {t} s",
               fill=INK, font=FONT)
        for j, (arm, track) in enumerate(tracks.items()):
            title = {"L": "Walking", "M": "Measure before going blind", "D": "Look down"}[arm]
            if track["down"][t] and not track["asleep"][t]:
                title += "   |   50 deg"
            image.paste(panel(track, t, title), (6 + 310 * j, 35))
        d.text((10, 362), "Blue: belly and heading      Green: mat      Red: estimate      Scale follows the approach",
               fill=INK, font=FONT)
        frames.append(image)
        if all(r["asleep"][t] for r in tracks.values()):
            break
    save_gif(frames + [frames[-1]] * 12, directory / f"exp277-{slip}-{seed}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("seeds", nargs="*", type=int)
    args = parser.parse_args()
    if not args.seeds:
        report(args.directory)
    for seed in args.seeds:
        film(args.directory, seed, int(args.slip))
