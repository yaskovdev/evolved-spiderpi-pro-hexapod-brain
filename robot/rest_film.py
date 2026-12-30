"""Exp304: three possible stops on one walk, alongside the same choice on three other paths."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import belief_film, guard_report, rest_trial
from robot.local_film import BLUE, FAINT, FONT, INK
from spider import belief_return as trial
from spider.show import save_gif


def comparison(directory, errors, layout, seed):
    batch, i = divmod(seed - rest_trial.FIRST, trial.BATCH)
    first = rest_trial.FIRST + batch * trial.BATCH
    runs = []
    for move in rest_trial.MOVES:
        with np.load(directory / f"{errors}-{layout}-{first}-{move}.npz") as archive:
            log = dict(archive)
        for rule in rest_trial.RULES if move == "look" else ("choice",):
            cut = rest_trial.stopped(log, rule)
            run = {k: v[i] if k in belief_film.STATIC else v[:, i] for k, v in cut.items()}
            end = int((~run["asleep"]).sum())
            extra = end < trial.LIMIT and not log["asleep"][end, i]
            runs.append((move, rule, run, end, extra))
    return runs


def film(directory, errors, layout, seed):
    runs = comparison(directory, errors, layout, seed)
    positions = np.vstack([runs[0][2]["disc"], *(r["pos"] for _, _, r, _, _ in runs),
                           *(r["end"] for _, _, r, _, _ in runs)])
    centre = .5 * (positions.min(axis=0) + positions.max(axis=0))
    scale = min(np.array([296, 210]) / (np.ptp(positions, axis=0) + .64))
    names = dict(stock="A", slow="Half speed", wait="Wait", look="Turn")
    frames = []
    for t in range(max(row[3] for row in runs) + 1):
        image = Image.new("RGB", (948, 640), "white")
        draw = ImageDraw.Draw(image)
        draw.text((8, 8), f"Exp304    |    {layout}    |    {errors}    |    seed {seed}    |    {t} s",
                  font=FONT, fill=INK)
        draw.text((473, 8), "Green: mat    Blue box: belly    Red cross: estimate    Red circle: contact",
                  font=FONT, fill=INK)
        for j, (move, rule, r, end, extra) in enumerate(runs):
            title = f"{names[move]} + {rule}"
            x, y = 6 + 314 * (j % 3), 33 + 300 * (j // 3)
            image.paste(belief_film.panel(r, t, title, centre, scale), (x, y))
            k = min(t, end, trial.LIMIT - 1)
            text = "No confirmed mat"
            if t >= end and not extra:
                text = "Teacher requested rest" if end < trial.LIMIT else "No rest"
            elif np.isfinite(r["gap"][k]):
                text = f"Now {r['now'][k]:.0%}   After step {r['next_step'][k]:.0%}   Gap {100*r['gap'][k]:.0f} cm"
            draw.text((x + 8, y + 271), text, font=FONT, fill=BLUE if extra and t >= end else INK)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 8, directory / f"exp304-{errors}-{layout}-{seed}.gif", 4)


def recorded(directory):
    rows = guard_report.read(directory / "recorded.tsv")
    frames = []
    for i in range(1, 7):
        part = [r for r in rows if r["walk"] == f"a{i}" and r["clock"] == "5"]
        if len(part) != 2:
            raise ValueError(f"expected two rules for A{i}")
        with Image.open(f"films/exp297-pair{i}.gif") as pair:
            for t in sorted({float(r["time"]) for r in part}):
                pair.seek(round(4 * t))
                image = Image.new("RGB", (864, 311), "white")
                image.paste(pair.crop((0, 0, 448, 270)), (0, 0))
                draw = ImageDraw.Draw(image)
                draw.text((460, 7), "Exp304    |    First extra rest or last walking decision", font=FONT, fill=INK)
                draw.rectangle((453, 29, 858, 268), fill=FAINT)
                for j, r in enumerate(part):
                    y = 46 + j * 104
                    rule = "10 cm" if r["rule"] == "wide" else "Choice"
                    if float(r["time"]) != t:
                        draw.text((464, y), f"{rule}    |    See decision at {r['time']} s", font=FONT, fill=INK)
                        continue
                    action = "Rest" if int(r["extra"]) else "Continue"
                    gap = 100 * float(r["gap"])
                    estimate = f"Estimate {gap:.1f} cm" if np.isfinite(gap) else "Mat not confirmed"
                    line = f"{rule}    |    {action} at {t:.2f} s    |    {estimate}"
                    draw.text((464, y), line, font=FONT, fill=BLUE)
                    if np.isfinite(gap):
                        msg = f"Overlap now {float(r['now']):.0%}    After step {float(r['next_step']):.0%}"
                        draw.text((464, y + 23), msg, font=FONT, fill=INK)
                    msg = "No reliable overhead measurement"
                    if r["overlap_cm"]:
                        msg = f"Overhead: signed overlap {float(r['overlap_cm']):+.1f} cm at {float(r['fix_s']):+.2f} s"
                    draw.text((464, y + 46), msg, font=FONT, fill=INK)
                draw.text((8, 283), "Recorded exp297 A, central clock offset. The measured pose is before lowering. "
                          "No new landing was observed.", font=FONT, fill=INK)
                frames.append(image)
    save_gif(frames + [frames[-1]], directory / "exp304-recorded.gif", .5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("layout", choices=trial.LAYOUTS, nargs="?")
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--errors", choices=rest_trial.REGIMES, default="persistent")
    args = parser.parse_args()
    if args.layout is None:
        recorded(args.directory)
    elif not args.seeds:
        parser.error("a layout needs at least one seed")
    for seed in args.seeds:
        film(args.directory, args.errors, args.layout, seed)
