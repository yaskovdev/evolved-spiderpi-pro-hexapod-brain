"""Exp432. Show the same draw across rooms, or two routes under the same history."""
import argparse
from itertools import product
from pathlib import Path
from shutil import copyfile

from robot import leg_trial, view_route_film as film, view_route_trial as trial


def four(gate, centre):
    return [(room, side, route) for room, route in zip(trial.ROOMS, (gate, centre), strict=True)
            for side in trial.FLANKS]


SHOW = (
    (4290002, "retry", "Retry", four("retry", "retry")),
    (4290002, "shared", "Hindsight / One", four("wide-60", "wide-60")),
    (4290003, "cross", "Hindsight / Left flank / Swap offsets",
     list(product(trial.ROOMS, ("left",), ("straight", "hold-36")))),
    (4290003, "post", "Hindsight / Post", four("straight", "hold-36")),
    (4290040, "alias", "Hindsight / Gate / Same inputs",
     list(product(("gate",), trial.FLANKS, ("wide-72", "wide+72")))),
    (4290015, "late", "Retry / No or late departure", four("retry", "retry")),
)


def movies(directory, source, out, capture):
    from robot import view_route_report

    starts, _ = view_route_report.locked(source)
    out.mkdir(parents=True, exist_ok=True)
    pairs, panels = set(), {}
    for seed, _, _, cases in SHOW:
        for room, flank, route in cases:
            layout = f"{flank}-block"
            g = starts[room, layout, seed]
            policy = "retry" if route == "retry" else f"{g['retry']['schedule']}:{route}"
            pairs.add((room, "block", str(seed), policy))
            panels[seed, room, flank, route] = policy
    if capture:
        copyfile(source / "fixed.tsv", out / "fixed.tsv")
        film.capture(directory, out, sorted(pairs), "retry")
        return
    from robot import leg_film, search_menu_film

    for seed, name, title, cases in SHOW:
        parts, models = [], {}
        for room, flank, route in cases:
            layout = f"{flank}-block"
            scene = f"{room}-{layout}"
            if scene not in models:
                key = trial.early_trial.CONDITION, layout, seed
                models[scene] = trial.scene(directory, room)(key).physics()
            policy = panels[seed, room, flank, route]
            path = out / "footage" / f"{scene}-{seed}-{policy.replace(':', '-')}.npz"
            label = f"{room.title()} / {flank.title()} / {route.title()}"
            part = film.panel(models[scene], path, starts[room, layout, seed], policy, label)
            part[0]["layout"] = scene
            parts.append(part)
        target = out / f"exp432-{seed}-{name}.gif"
        leg_film.render(models[scene], parts, target, "432", f"Block / {title}", str(seed),
                        layouts=models, footer=search_menu_film.footer, extra_height=66)
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    movies(args.directory, args.source, args.out, args.capture)
