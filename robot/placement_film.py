"""Exp391. Illustrate the same placement from verified histories. Yellow is the watch, not a wall."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_film, mirror_trial, placement_trial as trial, staged_film, watch_film
from robot.speed_loop_report import indexed


def film(directory, out, seed, panels):
    start, disc, scale, _, _ = trial.inputs(directory, seed)
    rows = indexed(out / "returns.tsv")
    audit = indexed(out / "audit.tsv")
    parts, models = [], {}
    for name in panels:
        watch, arm = name.split(":")
        key = trial.CONDITION, watch, seed
        if watch not in models:
            room = trial.scene(start, disc, scale, seed, watch, "ordinary")
            models[watch] = watch_film.overlay(room)
        path = out / mirror_trial.filename(key)
        if sha256(path.read_bytes()).hexdigest() != audit[*key, "still"]["history_sha256"]:
            raise ValueError("motion does not match scored trace")
        row = rows[*key, arm]
        with np.load(path) as z:
            part = staged_film.panel(models[watch], z, row, prefix=watch.title() + "   |   ")
        part[0].pop("mark_tick")
        parts.append(part)
    path = out / f"exp391-{seed}.gif"
    title = f"Grid   |   Disc {start['walk'].upper()}"
    leg_film.render(next(iter(models.values())), parts, path, "391", title, str(seed), layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{w}:{a}" for w, a in product(trial.WATCHES, trial.ARMS)])
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.panels)
