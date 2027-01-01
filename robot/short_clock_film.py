"""Exp435. Replay the switch online and require the scored commands, poses and contact traces."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import placement_trial as grid, short_clock_report, short_clock_trial as trial


def film(directory, folder, lock, setting, watch, seed, arms):
    trial.leg_trial.controller(directory)
    from robot import leg_film, staged_film, watch_film

    rows = short_clock_report.collect(directory, folder, lock, False)[setting, watch, seed]
    inputs = grid.inputs(directory, seed)
    start, disc, scale, _, _ = inputs
    model = watch_film.overlay(grid.scene(start, disc, scale, seed, watch, "ordinary"))
    ages, _ = trial.transport_trial.clocks(trial.transport_trial.ages(directory), seed, "mid",
                                           seconds=trial.watch_trial.SECONDS + 1)
    tape, _ = trial.client.blocks(trial.sector_blocks.library(directory), start["walk"], seed)
    parts = []
    with TemporaryDirectory() as tmp:
        options = directory, Path(tmp), seed, setting, inputs, ages, tape, trial.floor(lock)
        controls = trial.execute(*options) if any(arm in grid.ARMS for arm in arms) else None
        for arm in arms:
            source = None if arm in grid.ARMS else arm
            scores, tracks = trial.execute(*options, source) if source else controls
            actual, = [r for r in scores if r["layout"] == watch and r["arm"] == arm]
            row = rows[arm]
            if any(str(v) != row[k] for k, v in actual.items()):
                raise ValueError("online replay differs from the scored walk")
            track = tracks[watch]["spinhold" if source else arm]
            part = staged_film.panel(model, {f"{arm}_{k}": v for k, v in track.items()}, row)
            info = part[0]
            info.pop("mark_tick")
            info["sectors"] = {int(r[0]): r[4:11] for r in track["decision"]}
            if source:
                info.update(label=arm.upper().replace("-", "/"), goal=row["goal"],
                            rules=f"{row['source'].title()}  {row['path']}")
            parts.append(part)
    path = folder / f"exp435-{setting}-{watch}-{seed}.gif"
    leg_film.render(model, parts, path, "435", f"{setting}  |  {watch}  |  {seed}", start["walk"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("setting", choices=trial.SETTINGS)
    parser.add_argument("watch", choices=trial.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    film(args.directory, args.folder, args.lock, args.setting, args.watch, args.seed, args.arms)
