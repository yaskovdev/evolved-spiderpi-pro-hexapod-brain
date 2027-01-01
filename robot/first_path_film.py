"""Exp443. Replay named fixed routes and render only walks matching the archived six-leg traces."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, view_route_film, view_route_replay, view_route_trial as trial


def movies(directory, source, out, walks, capture):
    from robot import guard_report, leg_film, post_pair_report, search_menu_film, view_route_report
    from robot.mat_replay import write

    starts, _ = view_route_report.locked(source)
    choices = {(r["room"], r["layout"], int(r["seed"])): r for r in guard_report.read(out / "routes.tsv")}
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    checked = []
    for room, layout, number, bias in walks:
        seed, shift = int(number), int(bias)
        key = trial.early_trial.CONDITION, layout, seed
        title = f"{room}-{layout}-{seed}"
        case, row = starts[room, layout, seed], choices[room, layout, seed]
        if not row["inputs"] or not shift:
            raise ValueError("expected a departure and a nonzero survey error")
        if not capture:
            model = trial.scene(directory, room)(key).physics()
            parts = []
        for name, label in (("retry", "Retry"), ("many", "Many"), ("pass", "Survey: Pass"),
                            ("gap", "Survey: Gap"), (f"gap{shift:+d}", f"Gap: {shift:+d} cm bias")):
            route = row[name]
            motion = f"{row['schedule']}:{route}"
            ref = case["menus"][row["schedule"]][route]
            if ref["inputs"] != row["inputs"] or name == "retry" and ref["digest"] != case["retry"]["digest"]:
                raise ValueError("not the matched departure")
            target = folder / f"{title}-{route}.npz"
            if capture:
                if not target.exists():
                    saved, _, trace = view_route_replay.replay(directory, room, key, motion, None)
                    if (saved["digest"] != ref["digest"]
                            or trial.fingerprint(post_pair_report.history(trace)) != row["inputs"]):
                        raise ValueError(f"not the archived walk: {title} {route}")
                    np.savez_compressed(target, **trace)
                continue
            parts.append(view_route_film.panel(model, target, case, motion, label))
            checked.append(dict(room=room, layout=layout, seed=seed, method=name, path=route,
                                schedule=row["schedule"], inputs=row["inputs"], digest=ref["digest"]))
        if not capture:
            caption = f"{room.title()} / {layout.title()} / survey in hindsight"
            leg_film.render(model, parts, out / f"exp443-{title}.gif", "443", caption, number,
                            footer=search_menu_film.footer, extra_height=66)
        print(title, flush=True)
    if not capture:
        write(out / "films.tsv", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--walk", nargs=4, metavar=("ROOM", "LAYOUT", "SEED", "BIAS_CM"),
                        action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    movies(args.directory, args.source, args.out, args.walk, args.capture)
