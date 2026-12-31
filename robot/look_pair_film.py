"""Exp395. Show usable reports, missed opportunities and actual search requests on the scored clock."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, look_pair_trial as trial, mirror_trial, region_report, staged_film
from robot.echo_clock import HZ
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import step_guard, world2d


def timeline(draw, left, top, row, tick):
    draw.text((left + 6, top), "Report", fill=GREEN, font=FONT)
    draw.text((left + 79, top), "Miss in view", fill=RED, font=FONT)
    draw.text((left + 191, top), "Out of view", fill=INK, font=FONT)
    for i, (visible, seen) in enumerate(row["frames"][:tick // HZ]):
        x = left + 7 + i * 7
        shade = GREEN if seen else RED if visible else FAINT
        draw.rectangle((x, top + 23, x + 5, top + 36), fill=shade)
    i = tick // HZ - 1
    if 0 <= i < len(row["turns"]) and row["turns"][i] is not None:
        turn = row["turns"][i]
        what = f"Turn {turn:+.1f} deg" if turn else "Hold"
        draw.text((left + 6, top + 41), f"Request at {i + 1} s: {what}", fill=BLUE, font=FONT)


def film(out, seed, mode, seconds):
    key = f"view-mid-{mode}", trial.layout(seed), seed
    folder = out / str(seconds)
    path = folder / mirror_trial.filename(key)
    audit = [r["history_sha256"] for r in guard_report.read(out / "audit.tsv")
             if region_report.key(r) == key and int(r["deadline"]) == seconds and r["history_sha256"]]
    if audit != [sha256(path.read_bytes()).hexdigest()]:
        raise ValueError("not the scored history")
    rows = {r["arm"]: r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key}
    model = trial.scene(key).physics()
    parts = []
    with np.load(path) as z:
        for arm in ("spinhold", *trial.EXTRA):
            part = staged_film.panel(model, z, rows[arm])
            seen, visible = z[arm + "_decision"][:, 1], z[arm + "_detection"][:, 0]
            n = int(rows[arm]["mark_tick"]) // HZ if rows[arm]["mark_tick"] else len(seen)
            requests = z[arm + "_queue"][:, 2]
            turns = [np.degrees(t * step_guard.TURN * world2d.DECIDE) if np.isfinite(v[4]) else None
                     for t, v in zip(requests, z[arm + "_views"])]
            part[0].update(frames=list(zip(visible[:n], seen[:n], strict=True)), turns=turns)
            parts.append(part)
    path = out / f"exp395-{mode}-{seed}-{seconds}.gif"
    leg_film.render(model, parts, path, "395", f"View   |   {mode.title()}   |   {seconds} s", str(seed),
                    footer=timeline, extra_height=66)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.MODES)
    parser.add_argument("seconds", type=int, choices=trial.DEADLINES)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.seconds)
