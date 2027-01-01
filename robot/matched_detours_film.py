"""Exp433. Carry just the offset, not the other room's search, pose or estimated goal."""
import argparse
from itertools import product
from pathlib import Path
from shutil import copyfile
from zipfile import Path as ZipPath, ZipFile

from robot import leg_trial, view_route_film as film, view_route_trial as trial

SHOW = {4290006: "carried", 4290025: "carried", 4290050: "rows", 4290110: "rows",
        4290036: "retry", 4290004: "retry"}


def choice(fixed, seed, room, flank, name):
    if name == "retry":
        return name
    layout = flank + "-block"
    local = fixed[seed, room, layout]
    if name == "carried":
        other = "centre" if room == "gate" else "gate"
        route = fixed[seed, other, layout]["matched"]
    else:
        route = local[name]
    return local["schedule"] + ":" + route


def movies(directory, source, frozen, out, capture):
    from robot import guard_report, view_route_report

    with ZipFile(frozen) as archive:
        rows = guard_report.read(ZipPath(archive, "exp433/fixed.tsv"))
    fixed = {(int(r["seed"]), r["room"], r["layout"]): r for r in rows}
    starts, _ = view_route_report.locked(source)
    out.mkdir(parents=True, exist_ok=True)
    if capture:
        copyfile(source / "fixed.tsv", out / "fixed.tsv")
        pairs = []
        for seed, base in SHOW.items():
            for room in (trial.ROOMS if seed == 4290006 else ("centre",)):
                for name in (base, "matched"):
                    if name != "retry":
                        policies = [choice(fixed, seed, room, f, name) for f in trial.FLANKS]
                        pairs.append((room, "block", str(seed), ",".join(policies)))
        film.capture(directory, out, pairs, "retry")
        return
    from robot import leg_film, search_menu_film

    for seed, base in SHOW.items():
        cross = seed == 4290006
        rooms, sides = (trial.ROOMS, ("left",)) if cross else (("centre",), trial.FLANKS)
        parts, models = [], {}
        for room, side, name in product(rooms, sides, (base, "matched")):
            layout = f"{side}-block"
            scene = f"{room}-{layout}"
            if scene not in models:
                key = trial.early_trial.CONDITION, layout, seed
                models[scene] = trial.scene(directory, room)(key).physics()
            policy = choice(fixed, seed, room, side, name)
            path = out / "footage" / f"{scene}-{seed}-{policy.replace(':', '-')}.npz"
            label = f"{(room if cross else side).title()} / {name.title()}"
            panel = film.panel(models[scene], path, starts[room, layout, seed], policy, label)
            panel[0]["layout"] = scene
            parts.append(panel)
        target = out / f"exp433-{seed}-{base}.gif"
        title = f"Block / {'Left' if cross else 'Centre'} / {base.title()} vs Matched"
        leg_film.render(models[scene], parts, target, "433", title, str(seed),
                        layouts=models, footer=search_menu_film.footer, extra_height=66)
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    movies(args.directory, args.source, args.frozen, args.out, args.capture)
