"""Exp457. Show the scored exposure opportunities beneath the actual pre-confirmation turns."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, coverage_trial as trial, feedback_trial as base, placement_trial as grid
from robot import sight_opportunities as sight


def footer(draw, x, y, row, tick):
    from robot.echo_clock import HZ
    from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED

    second = min(tick // HZ, len(row["slots"]))
    switch = int(row["switch"] or 0)
    title = f"Blank turn at {switch} s" if 0 < switch <= second else "Before confirmation"
    draw.text((x + 6, y), title + "   |   1 s / column", fill=INK, font=FONT)
    for j, field in enumerate(sight.STAGES):
        top = y + 21 + j * 19
        draw.text((x + 6, top), field.title(), fill=INK, font=FONT)
        for i, slot in enumerate(row["slots"][:second]):
            left = x + 67 + 6 * i
            passed = slot[field + "_ticks" if j < 2 else field]
            colour = GREEN if passed else RED if field == "raw" and slot["copied"] else FAINT
            draw.rectangle((left, top + 2, left + 4, top + 14), fill=colour)
    if 0 < switch <= second:
        left = x + 66 + (switch - 1) * 6
        draw.line((left, y + 21, left, y + 112), fill=BLUE)
    draw.text((x + 6, y + 118), "Green: yes", fill=GREEN, font=FONT)
    draw.text((x + 108, y + 118), "Orange: copied miss", fill=RED, font=FONT)


def film(directory, out, watch, seed, delay, capture):
    base.calibrated(directory)
    from robot import guard_report, view_coverage

    rows = {r["arm"]: r for r in guard_report.read(out / "motions.tsv")
            if int(r["seed"]) == seed and r["layout"] == watch and r["delays"] == delay}
    start, ages, sectors, tape = base.setup(directory, seed)
    folder = out / "footage"
    if capture:
        folder.mkdir(exist_ok=True)
    else:
        from robot import leg_film, staged_film, watch_film

        room = grid.scene(*start[:3], seed, watch, "ordinary")
        model = watch_film.overlay(room)
        parts = []
    tag = f"{delay}-{watch}-{seed}"
    for arm in ("spinhold", *view_coverage.MODES):
        path = folder / f"{tag}-{arm}.npz"
        r = rows[arm]
        if capture:
            with TemporaryDirectory() as tmp:
                setup = start, ages, sectors, tape
                if arm == "spinhold":
                    _, traces = base.execute(directory, Path(tmp), seed, delay, "copy", *setup, arms=("spinhold",))
                else:
                    _, traces, _ = trial.simulate(directory, Path(tmp), seed, delay, setup, arm)
                trace = traces[watch, "spinhold"]
        else:
            with np.load(path) as data:
                trace = dict(data)
        if blank_turn_trial.digest(trace) != r["digest"] or base.physical(trace) != r["physical"]:
            raise ValueError(f"different scored walk: {path}")
        if capture:
            np.savez_compressed(path, **trace)
        else:
            stats, slots = sight.prefix(r, room, trace, ages)
            stats["search_seconds"] = stats.pop("seconds")
            if any(str(v) != r[k] for k, v in stats.items()):
                raise ValueError(f"different search or opportunities: {path}")
            panel = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, r)
            panel[0]["slots"] = slots
            parts.append(panel)
    if not capture:
        target = out / f"exp457-{tag}.gif"
        leg_film.render(model, parts, target, "457", tag, start[0]["walk"], footer=footer, extra_height=142)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("watch", choices=base.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("delay", choices=trial.command_feedback.DELAYS)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    film(args.directory, args.out, args.watch, args.seed, args.delay, args.capture)
