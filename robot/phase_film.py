"""Exp436. Replay the selected deadline online and show the first confirmation and the actual stop."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import phase_report, phase_trial as trial, placement_trial as grid

LABEL = {"short": "24 s", "finish": "If marked", "long": "40 s"}


def film(directory, folder, setting, watch, seed, panels):
    cases = phase_report.load(directory, folder, False)
    from robot import leg_film, staged_film, watch_film

    start, disc, scale, _, _ = grid.inputs(directory, seed)
    model = watch_film.overlay(grid.scene(start, disc, scale, seed, watch, "ordinary"))
    parts = []
    with TemporaryDirectory() as tmp:
        results = trial.replay(directory, Path(tmp), seed, setting, True)
        for panel in panels:
            budget, arm = panel.split("-")
            expected = cases[seed, setting, watch, arm][budget]
            rows, tracks = results[expected["budget"]]
            if any(expected[k] != v for k, v in rows[watch][arm].items()):
                raise ValueError("replay differs from the scored walk")
            track = tracks[watch][arm]
            part = staged_film.panel(model, {f"{arm}_{k}": v for k, v in track.items()}, expected)
            part[0].update(clock=" " + LABEL[budget], sectors={int(r[0]): r[4:11] for r in track["decision"]})
            parts.append(part)
    path = folder / f"exp436-{setting}-{watch}-{seed}.gif"
    leg_film.render(model, parts, path, "436", f"{setting}  |  {watch}  |  {seed}", start["walk"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("setting", choices=trial.SETTINGS)
    parser.add_argument("watch", choices=trial.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{b}-{a}" for b in LABEL for a in grid.ARMS])
    args = parser.parse_args()
    film(args.directory, args.folder, args.setting, args.watch, args.seed, args.panels)
