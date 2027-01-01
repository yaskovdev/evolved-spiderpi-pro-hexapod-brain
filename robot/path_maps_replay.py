"""Exp442. Repeat map choices online on the six-leg host and render only matched trajectories."""
import argparse
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from robot import leg_trial, view_route_film as film, view_route_trial as trial, view_route_walk


def scan_for(method):
    from robot import path_maps as model, recheck_search, return_walk

    class Scan(recheck_search.Scan):
        def __init__(self):
            super().__init__(return_walk.SPEEDS, "retry")
            self.reports = []

        def decide(self, o, teacher, previous, proposed):
            self.reports.append(bool(o["seen"][0]))
            return super().decide(o, teacher, previous, proposed)

        def choose(self, i, points):
            self.centre = self.axis[i], self.distance[i]
            return super().choose(i, points)

        def select(self, scores):
            full, _ = model.decide(np.asarray(self.polls), np.asarray(self.ranges), np.asarray(self.reports),
                                   *self.centre, self.axis[0], self.distance[0])
            return full[1][model.METHODS.index(method)]

    return Scan()


def replay(directory, room, key, method):
    from robot import post_pair_report, view_route_replay

    if method == "retry":
        result, _, track = view_route_replay.replay(directory, room, key, method, None)
        schedule, choice = result["schedule"], result["path"]
    else:
        scan = scan_for(method)
        run, _ = view_route_walk.motion(directory, room, key)
        _, track = run(search_move=scan)
        schedule, choice = "turn", scan.choice
        if scan.side is not None:
            schedule = ("left" if scan.side == 1 else "right") + str(len(scan.checks) - 1)
    prefix = trial.fingerprint(post_pair_report.history(track)) if choice else ""
    return schedule, choice, prefix, track


def movies(directory, source, frozen, out, walks, methods, capture):
    from robot import guard_report, leg_film, search_menu_film, view_route_report
    from robot.mat_replay import write

    with ZipFile(frozen) as z:
        fixed = {(r["room"], r["layout"], int(r["seed"])): r
                 for r in guard_report.read(ZipPath(z, "exp442/fixed.tsv"))}
    if not capture:
        starts, _ = view_route_report.locked(source)
    folder = out / "footage"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for room, layout, number in walks:
        seed = int(number)
        key = trial.early_trial.CONDITION, layout, seed
        title = f"{room}-{layout}-{seed}"
        saved = fixed[room, layout, seed]
        if not capture:
            case = starts[room, layout, seed]
            model = trial.scene(directory, room)(key).physics()
            parts = []
        for name in methods:
            target = folder / f"{title}-{name}.npz"
            if capture:
                schedule, path, prefix, track = replay(directory, room, key, name)
                if (schedule != saved["schedule"] or prefix != saved["inputs"]
                        or name != "retry" and (path or "") != saved[name]):
                    raise ValueError(f"changed prefix or online choice: {title} {name}")
                np.savez_compressed(target, **track)
                print(title, name, path, flush=True)
                continue
            row = case["retry"] if name == "retry" or not saved[name] else case["menus"][saved["schedule"]][saved[name]]
            policy = "retry" if row is case["retry"] else row["schedule"] + ":" + row["arm"]
            part = film.panel(model, target, case, policy, name.title())
            parts.append(part)
            rows.append(dict(room=room, layout=layout, seed=seed, method=name, schedule=row["schedule"],
                             path=row["arm"], inputs=row["inputs"], digest=row["digest"]))
        if not capture:
            path = out / f"exp442-{title}.gif"
            leg_film.render(model, parts, path, "442", f"{room.title()} / {layout.title()} / local maps",
                            number, footer=search_menu_film.footer, extra_height=66)
            print(path, flush=True)
    if not capture:
        write(out / "online.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--walk", nargs=3, metavar=("ROOM", "LAYOUT", "SEED"), action="append", required=True)
    parser.add_argument("--methods", nargs="+", default=["retry", "single", "prior", "every", "many"])
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    movies(args.directory, args.source, args.frozen, args.out, args.walk, args.methods, args.capture)
