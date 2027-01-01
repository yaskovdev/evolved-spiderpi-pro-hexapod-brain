"""Exp459. Capture on the scoring PC. Render the verified traces in their own furniture."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, chair_trial as trial


def turn_footer(draw, x, y, row, tick):
    from robot import feedback_film
    from robot.local_film import BLUE, FONT

    feedback_film.copy_footer(draw, x, y, row, tick)
    if row["depart"] and tick >= int(row["depart"]):
        first, second = (100 * float(row[k]) for k in ("bend", "second"))
        reached = row["handoff"] and tick >= int(row["handoff"])
        label = f"Offsets {first:+.0f}, {second:+.0f} cm" + ("   |   Past first" if reached else "")
        if "aim" in row:
            aim = "Centre" if row["aim"] == "0" else f"Point {row['aim']}"
            label = f"Echoes: {row['used']}   |   Bend {first:+.0f} cm   |   {aim}"
        draw.text((x + 6, y + 42), label, font=FONT, fill=BLUE)


def film(directory, out, seed, stream, delay, budget, choices, capture, *, turn=False, entry=False, buffer=False):
    trial.base.calibrated(directory)
    from robot import chair_buffer_trial, chair_entry_trial, chair_room, chair_turn_trial, guard_report

    path = out / f"part-{seed}.tsv"
    rows = [r for r in guard_report.read(path if path.exists() else out / "motions.tsv") if int(r["seed"]) == seed]
    if buffer:
        runner, study = chair_buffer_trial, "462"
    elif entry:
        runner, study = chair_entry_trial, "461"
    elif turn:
        runner, study = chair_turn_trial, "460"
    else:
        runner, study = trial, "459"
    variant = runner is not trial
    groups = runner.check(rows, seed)
    tape = trial.clocks(directory, seed)
    tag = f"{stream}-{delay}-{budget}-{seed}"
    folder = out / "footage"
    if capture:
        folder.mkdir(exist_ok=True)
    else:
        from robot import echo_clock, feedback_audit, feedback_film, leg_film, settle_trial, staged_film

        models, panels = {}, []
    for choice in choices:
        layout, estimate, arm = choice.split("-")
        row = groups[layout, stream, delay, estimate, arm][budget]
        furniture = chair_room.Furniture(seed, layout)
        if trial.inputs(furniture, seed, layout, tape) != (row["layout_hash"], row["noise_hash"]):
            raise ValueError("changed room or sensor tape")
        path = folder / f"{tag}-{choice}.npz"
        if capture:
            seconds = trial.deadline.FINISH if row["original"] else trial.deadline.SHORT
            with TemporaryDirectory() as tmp:
                if variant and (arm == "joint" or arm not in trial.grid.ARMS):
                    result, trace = runner.motion(directory, Path(tmp), seed, layout, stream, delay, arm,
                                                  seconds, furniture, tape)
                else:
                    actual, tracks = trial.simulate(directory, Path(tmp), seed, layout, stream, delay, estimate,
                                                    (arm,), seconds, furniture, tape)
                    result, trace = actual[arm], tracks[arm]
            if any(row[k] != v for k, v in result.items() if k != "reused"):
                raise ValueError(f"changed outcome: {path}")
        else:
            with np.load(path) as z:
                trace = dict(z)
        if blank_turn_trial.digest(trace) != row["digest"] or trial.base.physical(trace) != row["physical"]:
            raise ValueError(f"wrong scored motion: {path}")
        if capture:
            np.savez_compressed(path, **trace)
            print(path, flush=True)
        else:
            if layout not in models:
                models[layout] = chair_room.Room(furniture, seed, layout).physics()
            prefix = f"{layout.title()} / " if variant else f"{layout.title()} / {estimate.title()} / "
            panel = staged_film.panel(models[layout], {f"{arm}_{k}": v for k, v in trace.items()}, row, prefix)
            if buffer:
                panel[0]["aim"] = row["goal"]
            ticks = np.arange(len(trace["signal"])) * echo_clock.EVERY
            q = trace["q"]
            actual = settle_trial.rotate((q[ticks, :2] - q[0, :2]).T, -settle_trial.heading(q[0])).T
            errors = 100 * np.linalg.norm(actual - trace["signal"][:, :2], axis=1)
            panel[0].update(gait=trace["action"], feedback=trace["feedback"],
                            orders=feedback_audit.orders(trace, estimate), error_cm=errors)
            panels.append(panel)
    if not capture:
        output = out / f"exp{study}-{tag}.gif"
        footer = turn_footer if variant else feedback_film.copy_footer
        leg_film.render(models[choices[0].split("-")[0]], panels, output, study, tag, row["walk"], layouts=models,
                        bounds=((0., -.87), (0., .87)), footer=footer, extra_height=66 if variant else 44)
        print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("choices", nargs="+", metavar="LAYOUT-ESTIMATE-ARM")
    parser.add_argument("--stream", choices=trial.STREAMS, default="block")
    parser.add_argument("--delay", choices=trial.command_feedback.DELAYS, default="ordinary")
    parser.add_argument("--budget", choices=trial.BUDGETS, default="finish")
    parser.add_argument("--capture", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--turn", action="store_true", help="exp460 two-waypoint comparison")
    mode.add_argument("--entry", action="store_true", help="exp461 side-first comparison")
    mode.add_argument("--buffer", action="store_true", help="exp462 old sonar packets")
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.stream, args.delay, args.budget, args.choices, args.capture,
         turn=args.turn, entry=args.entry, buffer=args.buffer)
