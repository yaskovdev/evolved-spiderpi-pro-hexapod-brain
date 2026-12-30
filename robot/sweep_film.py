"""Exp305. The scored paths, flank observations and original route choices."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import belief_film, rest_trial, sweep_trial
from robot.local_film import BLUE, FONT, GREEN, INK, RED
from spider import belief_return as trial, sonar_route, world2d
from spider.show import save_gif

LABELS = ("A: original", "Half speed", "Half + choice", "Face", "Turn: centre only", "Turn: all echoes")


def tracks(directory, errors, layout, seed):
    batch, i = divmod(seed - sweep_trial.FIRST, trial.BATCH)
    first = sweep_trial.FIRST + batch * trial.BATCH
    for move in ("stock", "slow", *sonar_route.ARMS):
        with np.load(directory / f"{errors}-{layout}-{first}-{move}.npz") as a:
            log = dict(a)
        for rule in (("original", "choice") if move == "slow" else ("original",) if move == "stock" else ("choice",)):
            cut = rest_trial.stopped(log, rule)
            yield {k: value[i] if k in belief_film.STATIC else value[:, i] for k, value in cut.items()}


def annotation(panel, run, t, centre, scale):
    if "scan" not in run:
        return ""
    end = min(t, int((~run["asleep"]).sum()), trial.LIMIT - 1)
    d = ImageDraw.Draw(panel)

    def xy(p):
        x, y = p - centre
        return 154 + scale * x, 134 - scale * y

    count = run["used"][:end + 1].sum()
    depart = np.flatnonzero(np.isfinite(run["bend"][:end + 1]))
    if len(depart):
        k = depart[0]
        b = run["bend"][k]
        h, goal = run["yaw"][k], run["target"][k]
        c, s = math.cos(h), math.sin(h)
        v = np.array([[c, -s], [s, c]]) @ goal
        left = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-9)
        path = [v * .0, v * .25 + b * left, v * .75 + b * left, v]
        d.line([xy(run["pos"][k] + p) for p in path], GREEN, 2)
        route = f"{abs(b)*100:.0f} cm {'left' if b > 0 else 'right'}" if b else "direct"
        return f"{count} echoes   |   {route}"
    if not np.isfinite(run["bearing"][end]):
        return "Facing the estimate" if run["scan"][end] else "Looking for the mat"
    echo = run["echo"][end]
    if 0 < echo < world2d.SONAR_MAX:
        h = run["yaw"][end]
        origin = run["pos"][end] + world2d.SONAR_X * np.array([math.cos(h), math.sin(h)])
        angles = h + sonar_route.BEARINGS
        arc = origin + min(echo, .85) * np.column_stack((np.cos(angles), np.sin(angles)))
        colour = GREEN if run["used"][end] else RED
        d.line((xy(origin), xy(arc[2])), colour, 1)
        if echo <= .85:
            d.line([xy(p) for p in arc], colour, 2)
        note = f"{echo:.2f} m" if run["used"][end] else "withheld"
    else:
        note = "no echo"
    return f"Look {run['scan'][:end].sum()}/13   |   {note}   |   kept {count}"


def film(directory, errors, layout, seed):
    runs = list(tracks(directory, errors, layout, seed))
    positions = np.vstack([runs[0]["disc"], *(r["pos"] for r in runs), *(r["end"] for r in runs)])
    centre = .5 * (positions.min(axis=0) + positions.max(axis=0))
    scale = min(np.array([296, 210]) / (np.ptp(positions, axis=0) + .64))
    frames = []
    for t in range(max(int((~r["asleep"]).sum()) for r in runs) + 1):
        image = Image.new("RGB", (948, 644), "white")
        d = ImageDraw.Draw(image)
        d.text((8, 8), f"Exp305    |    {layout}    |    {errors}    |    {seed}    |    {t} s", font=FONT, fill=INK)
        d.text((411, 8), "Green: chosen path     Blue: actual path     Red circle: contact", font=FONT, fill=INK)
        for j, (r, title) in enumerate(zip(runs, LABELS, strict=True)):
            panel = belief_film.panel(r, t, title, centre, scale)
            note = annotation(panel, r, t, centre, scale)
            x, y = 6 + 314 * (j % 3), 33 + 301 * (j // 3)
            image.paste(panel, (x, y))
            d.text((x + 8, y + 273), note, font=FONT, fill=BLUE)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 8, directory / f"exp305-{errors}-{layout}-{seed}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("layout", choices=trial.LAYOUTS)
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--errors", choices=sweep_trial.REGIMES, default="persistent")
    args = parser.parse_args()
    for seed in args.seeds:
        film(args.directory, args.errors, args.layout, seed)
