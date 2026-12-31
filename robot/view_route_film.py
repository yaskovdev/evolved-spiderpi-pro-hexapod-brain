"""Exp429. Capture scored motions on the PCs. Render those arrays without resimulating on the Mac."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_trial, leg_trial, view_route_fixed as fixed, view_route_replay as online
from robot import view_route_trial as trial


def panels(room, stream, seed, base, choice):
    choices = choice.split(",")
    if len(choices) == 1:
        choices *= 2
    for flank, action in zip(trial.FLANKS, choices, strict=True):
        layout = f"{flank}-{stream}"
        for policy in (base, action):
            label = policy.title() if ":" not in policy else "Hindsight"
            name = f"{room}-{layout}-{seed}-{policy.replace(':', '-')}.npz"
            yield (trial.early_trial.CONDITION, layout, seed), policy, f"{flank.title()} / {label}", name


def capture(directory, out, pairs, base):
    lock = online.assignments(out / "fixed.tsv")
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    for room, stream, seed, choice in pairs:
        for key, policy, _, name in panels(room, stream, int(seed), base, choice):
            target = folder / name
            if not target.exists():
                _, _, trace = online.replay(directory, room, key, policy, lock[int(seed)])
                np.savez_compressed(target, **trace)
                print(name, flush=True)


def panel(model, target, g, policy, label):
    from robot import region_report, search_menu, staged_film

    if ":" in policy:
        schedule, arm = policy.split(":")
        r = g["menus"][schedule][arm]
    else:
        r = g[policy]
    with np.load(target) as z:
        track = {k: z[k] for k in z.files}
    if blank_turn_trial.digest(track) != r["digest"]:
        raise ValueError(f"film does not match scored motion: {target}")
    result = staged_film.panel(model, {f"{r['arm']}_{k}": v for k, v in track.items()}, r)
    row = result[0]
    _, side = search_menu.SCHEDULES[r["schedule"]]
    move = {None: "Turn", 0: "Pause", 1: "Step left", -1: "Step right"}[side]
    first = g["offers"][0]["tick"] if g["offers"] else np.inf
    tick = int(r["tick"]) if r["tick"] else None
    row.update(label=label, path=r["arm"], timing=(first, tick, move),
               leave=int(r["departure"]) if r["departure"] else None)
    if tick is not None:
        row["delay"] = tick, tick + int(r["override"]), move
    counts = (track["touch"] != 0).cumsum()
    row["elapsed"] = np.r_[0., counts[region_report.STEPS - 1::region_report.STEPS] / 500]
    np.testing.assert_allclose(row["elapsed"][-1], float(r["contact_s"]), rtol=0., atol=1e-10)
    return result


def render(directory, out, pairs, base):
    from robot import leg_film, search_menu_film, view_route_report

    starts = fixed.collect(out)
    list(view_route_report.select(starts, online.assignments(out / "fixed.tsv")))
    for room, stream, seed, choice in pairs:
        parts, models = [], {}
        for key, policy, label, name in panels(room, stream, int(seed), base, choice):
            layout = key[1]
            if layout not in models:
                models[layout] = trial.scene(directory, room)(key).physics()
            g = starts[room, layout, int(seed)]
            parts.append(panel(models[layout], out / "footage" / name, g, policy, label))
        title = f"{room.title()} / Both / {stream.title()} / {base} vs {choice}"
        target = out / f"exp429-{room}-{stream}-{seed}-{base}-{choice.replace(':', '-').replace(',', '_')}.gif"
        leg_film.render(models[layout], parts, target, "429", title, seed, layouts=models,
                        footer=search_menu_film.footer, extra_height=66)
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--base", choices=(*online.REFERENCES, "constant"), default="retry")
    parser.add_argument("--pair", nargs=4, metavar=("ROOM", "STREAM", "SEED", "CHOICE"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    (capture if args.capture else render)(args.directory, args.out, args.pair, args.base)
