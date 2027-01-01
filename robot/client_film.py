"""Exp401. Show matched motions with the same observation history as the scored walk."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import client_trial as trial, leg_trial, mirror_trial, placement_trial as grid, sector_blocks


def film(directory, out, seed, watch, panels):
    leg_trial.controller(directory)
    from robot import guard_report, leg_film, staged_film, watch_film

    def rows(name):
        return {(r["setting"], r["arm"]): r for r in guard_report.read(out / f"{name}.tsv")
                if int(r["seed"]) == seed and r["layout"] == watch}

    start, disc, scale, _, _ = grid.inputs(directory, seed)
    model = watch_film.overlay(grid.scene(start, disc, scale, seed, watch, "ordinary"))
    scores, audit = rows("returns"), rows("audit")
    parts = []
    for panel in panels:
        name, arm = panel.split(":")
        path = out / f"{name}-{watch}-{seed}.npz"
        digest = audit[name, "still"]["history_sha256"]
        if not path.exists():
            tape, _ = trial.blocks(sector_blocks.library(directory), start["walk"], seed)
            with TemporaryDirectory(dir=out) as tmp:
                trial.simulate(directory, Path(tmp), seed, name.split("-"), tape, watches=[watch])
                motion = Path(tmp) / mirror_trial.filename((grid.CONDITION, watch, seed))
                if sha256(motion.read_bytes()).hexdigest() != digest:
                    raise ValueError("replayed motion does not match scored motion")
                motion.rename(path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("wrong motion archive")
        with np.load(path) as z:
            part = staged_film.panel(model, z, scores[name, arm], name.replace("-", " ").title() + "  |  ")
            part[0].pop("mark_tick")
            part[0]["sectors"] = {int(r[0]): r[4:11] for r in z[arm + "_decision"]}
        parts.append(part)
    path = out / f"exp401-{watch}-{seed}.gif"
    leg_film.render(model, parts, path, "401", f"{watch.title()}  |  {seed}", start["walk"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("watch", choices=trial.WATCHES)
    parser.add_argument("panels", nargs="+", choices=["-".join(cell) + ":" + arm
                                                      for cell, arm in product(trial.CELLS, grid.ARMS)])
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.watch, args.panels)
