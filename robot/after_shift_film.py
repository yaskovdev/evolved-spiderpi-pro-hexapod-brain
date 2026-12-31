"""Exp413. Replay the same search and the departures it produced, on the scored clock."""
import argparse
from pathlib import Path

from robot import after_shift_trial as trial, blank_turn_report, leg_trial, post_visibility


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, INK, FONT

    if tick < row["departure"]:
        draw.text((left + 6, top), "Same search and scan", fill=BLUE, font=FONT)
        return
    motion = 100 * row["transverse_m"]
    draw.text((left + 6, top), f"Shift across goal line: {motion:+.1f} cm", fill=BLUE, font=FONT)
    first, second = row["waypoints"]
    draw.text((left + 6, top + 20), f"Bends: {100 * first:+.0f}, {100 * second:+.0f} cm  (+ left)", fill=INK, font=FONT)


def film(out, job, saved, extra):
    from robot import early_routes, leg_film, rank_trial, staged_film

    _, room, key, *_ = job
    paths = ["stay", "cross", "straight"]
    if extra:
        if extra not in early_routes.PATHS:
            raise ValueError("expected a fixed path")
        paths.append(extra)
    choice, rows, audit, history, tracks = trial.walk(job, paths)
    if history is None:
        raise ValueError("no route after the step")
    for record in audit:
        if trial.prior.strings(dict(room=room, **record)) != saved[room, *key, record["arm"]]:
            raise ValueError("regenerated motion differs from the scored walk")
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    parts = []
    for name in ("reveal", *paths):
        arm = choice.get(name, name)
        t = tracks[arm]
        part = staged_film.panel(model, {f"{arm}_{k}": v for k, v in t.items()}, rows[arm])
        row = part[0]
        row["label"] = "Hindsight" if name == extra else name.title()
        row["departure"], row["transverse_m"] = choice["departure"], choice["transverse_m"]
        bend = float(row["bend"])
        row["waypoints"] = early_routes.PATHS.get(arm, (bend, bend / 2))
        step = "Step left" if choice["side"] > 0 else "Step right"
        row["delay"] = choice["tick"], choice["tick"] + audit[0]["override"], step
        parts.append(part)
    mode, layout, seed = key[0].split("-")[-1], key[1], key[2]
    label = f"{room} / {mode} / {layout}".title()
    target = out / f"exp413-{room}-{mode}-{layout}-{seed}.gif"
    leg_film.render(model, parts, target, "413", label, str(seed), footer=footer, extra_height=44)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("room", choices=post_visibility.ROOMS)
    parser.add_argument("mode", choices=trial.gate.MODES)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("--extra", help="show one hindsight alternative, e.g. taper-48")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    jobs = {(j[1], *j[2]): j for j in trial.jobs(args.directory)}
    selected = jobs[args.room, "view-mid-" + args.mode, args.layout, args.seed]
    film(args.out, selected, blank_turn_report.indexed(args.out / "audit.tsv"), args.extra)
