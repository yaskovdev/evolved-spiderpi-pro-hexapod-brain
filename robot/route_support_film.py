"""Exp414. Compare the default, Paired, Sweep and History after an identical search."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import after_shift_trial, blank_turn_trial, clutter_film, leg_trial, mirror_trial, post_visibility
from robot import rank_trial, route_support_choices, route_support_fit as fit, route_support_report, shared_trial


def recover(directory, room, key, case, job, rows):
    if job is not None:
        labels = tuple(dict.fromkeys(r["arm"] for r in rows if r["arm"] != "reveal"))
        _, _, _, _, tracks = after_shift_trial.walk(job, labels)
        if any(blank_turn_trial.digest(tracks[r["arm"]]) != r["audit"]["digest"] for r in rows):
            raise ValueError("different post-step walk")
        return {f"{a}_{k}": v for a, t in tracks.items() for k, v in t.items()}
    with TemporaryDirectory() as tmp:
        walk = partial(shared_trial.walk, draw=post_visibility.ROOMS[room])
        clutter_film.restore(directory, Path(tmp), key, case["menu_sha256"], walk=walk)
        with np.load(Path(tmp) / mirror_trial.filename(key)) as z:
            return {k: z[k] for k in z.files if k.split("_", 1)[0] in {r["arm"] for r in rows}}


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, INK, FONT

    if tick < row["choice_tick"]:
        draw.text((left + 6, top), "Same search and scan", fill=BLUE, font=FONT)
    else:
        first, second = row["waypoints"]
        draw.text((left + 6, top), f"Bends: {first * 100:+.0f}, {second * 100:+.0f} cm  (+ left)", fill=INK, font=FONT)


def film(directory, out, room, key, case, job):
    from robot import early_routes, leg_film, staged_film

    step = bool(case["choice"]["reveal"])
    baseline = "reveal" if step else "spinhold"
    if step != (job is not None) or not case[baseline]["bend"]:
        raise ValueError("expected a scored departure")
    rows = [case[baseline]] + [case["reveal-" + m if step else m] for m in fit.FITS]
    data = recover(directory, room, key, case, job, rows)
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    parts = []
    for name, r in zip(("Reveal" if step else "SpinHold", "Paired", "Sweep", "History"), rows, strict=True):
        part = staged_film.panel(model, data, r)
        row = part[0]
        bend = float(row["bend"])
        row.update(label=name, choice_tick=int(r["audit"]["departure"]),
                   waypoints=early_routes.PATHS.get(r["arm"], (bend, bend / 2)))
        if step:
            tick = int(case["choice"]["tick"])
            side = "left" if int(case["choice"]["reveal"]) > 0 else "right"
            row["delay"] = tick, tick + int(r["audit"]["override"]), "Step " + side
        parts.append(part)
    mode, layout, seed = key[0].split("-")[-1], key[1], key[2]
    target = out / f"exp414-{room}-{mode}-{layout}-{seed}.gif"
    title = f"{room.title()} / {mode.title()} / {layout.title()}"
    leg_film.render(model, parts, target, "414", title, str(seed), footer=footer, extra_height=22)
    print(target, flush=True)


def main(directory, out, walks):
    leg_trial.controller(directory)
    root = directory.parent
    runs = route_support_choices.replay(root, out, fit.predictors(root, out), verify=True)
    rooms, *_ = route_support_report.collect(directory, runs)
    jobs = {(j[1], j[2]): j for j in after_shift_trial.jobs(directory)}
    for room, mode, layout, seed in walks:
        key = "view-mid-" + mode, layout, int(seed)
        film(directory, out, room, key, rooms[room][key], jobs.get((room, key)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", required=True, action="append", nargs=4, metavar=("ROOM", "ECHO", "LAYOUT", "SEED"))
    args = parser.parse_args()
    main(args.directory, args.out, args.walk)
