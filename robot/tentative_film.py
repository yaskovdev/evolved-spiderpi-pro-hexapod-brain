"""Exp456. Matched approaches, including the delay before a requested descent."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, feedback_trial, tentative_rest, tentative_trial


def footer(draw, x, y, row, tick):
    from robot import echo_clock
    from robot.local_film import BLUE, FONT

    call = row["call"]
    if call and tick >= int(call):
        text = f"Ask at {int(call) / echo_clock.HZ:g} s"
        if row["stop"] == "rest":
            text += f"   |   Lower at {float(row['seconds']):.2f} s"
        else:
            text += "   |   Not delivered"
    else:
        text = "No extra stop"
        if row["rule"] != "copy":
            second = tick // echo_clock.HZ
            if second in row["history"]:
                r = row["history"][second]
                p = r["sheet" if row["rule"] == "sheet" else "chance"]
                text = f"Age {r['age']:g} s   |   Overlap {p:.1%}"
                if row["rule"] == "ten" and r["age"] > 10:
                    text += " (expired)"
    draw.text((x + 6, y), text, fill=BLUE, font=FONT)


def film(directory, folder, watch, seed, delay, arm, rules, capture):
    feedback_trial.calibrated(directory)
    from robot import guard_report

    rows = {r["rule"]: r for r in guard_report.read(folder / "motions.tsv")
            if (r["layout"], int(r["seed"]), r["delays"], r["arm"]) == (watch, seed, delay, arm)}
    key = f"{delay}-{watch}-{seed}-{arm}"
    footage = folder / "footage"
    if capture:
        footage.mkdir(exist_ok=True)
        args = feedback_trial.setup(directory, seed)
    else:
        from robot import leg_film, staged_film, watch_film

        start, disc, scale, _, _ = feedback_trial.inputs(directory, seed)
        model = watch_film.overlay(feedback_trial.grid.scene(start, disc, scale, seed, watch, "ordinary"))
        panels = []
    for rule in rules:
        row = rows[rule]
        tick = int(row["call"]) if row["call"] else None
        path = footage / f"{key}-{tick or 'original'}.npz"
        if capture and not path.exists():
            with TemporaryDirectory() as tmp:
                _, tracks = tentative_trial.execute(directory, Path(tmp), seed, delay, args, arm=arm, tick=tick)
            trace = tracks[watch, arm]
            np.savez_compressed(path, **trace)
        with np.load(path) as z:
            trace = dict(z)
        if blank_turn_trial.digest(trace) != row["digest"] or feedback_trial.physical(trace) != row["physical"]:
            raise ValueError(f"different film motion: {path}")
        if not capture:
            data = {f"{arm}_{k}": v for k, v in trace.items()}
            part = staged_film.panel(model, data, row, rule.title() + " / ")
            history = tentative_rest.replay(trace["decision"], trace["signal"], trace["queue"])
            part[0]["history"] = {r["time"]: r for r in history}
            panels.append(part)
    if not capture:
        target = folder / f"exp456-{key}.gif"
        leg_film.render(model, panels, target, "456", key, start["walk"], footer=footer, extra_height=26)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("watch")
    parser.add_argument("seed", type=int)
    parser.add_argument("delay")
    parser.add_argument("arm")
    parser.add_argument("rules", nargs="+", choices=("copy", *tentative_rest.RULES))
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    film(**vars(args))
