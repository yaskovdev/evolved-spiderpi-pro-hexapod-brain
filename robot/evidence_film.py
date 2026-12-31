"""Exp396. Keep the earliest differing range visible when the two walks reach the fork."""
import argparse
from pathlib import Path

import numpy as np

from robot import echo_clock, flank_film, guard_report, leg_film, mirror_trial, post_pair_report, speed_loop_trial
from robot.local_film import BLUE, FONT, INK, RED


def first(left, right):
    if len(left[1]) != len(right[1]):
        raise ValueError("film needs a common departure time")
    channels = (("Sector", left[1][:, 4:11], right[1][:, 4:11], echo_clock.HZ, 1),
                ("Sonar", left[0][:, 3:4], right[0][:, 3:4], echo_clock.EVERY, 0))
    events = []
    for name, a, b, rate, offset in channels:
        for i, j in np.argwhere(a != b):
            events.append(((i + offset) * rate, f"{name} at {(i + offset) * rate / echo_clock.HZ:.1f} s",
                           {"left": a[i, j], "right": b[i, j]}))
    return min(events, key=lambda e: e[0], default=None)


def footer(draw, left, top, row, tick):
    change = row["first_difference"]
    if change is not None and tick >= change[0]:
        side = row["layout"].split("-")[0]
        value = change[2][side]
        limit = 2. if change[1].startswith("Sector") else 4.
        report = f"{100 * value:.0f} cm" if value < limit else "no return"
        draw.text((left + 6, top), f"{change[1]}: {report}", fill=RED, font=FONT)
    else:
        draw.text((left + 6, top), "No range difference before fork yet", fill=INK, font=FONT)
    if tick >= row["fork"]:
        draw.text((left + 6, top + 22), row["comparison"], fill=BLUE, font=FONT)


def film(archive, out, seed, mode, stream, panels):
    condition = f"view-mid-{mode}"
    keys = [(condition, f"{side}-{stream}", seed) for side in ("left", "right")]
    pair, = [r for r in guard_report.read(out / "pairs.tsv")
             if r["condition"] == f"{mode}-{stream}" and int(r["seed"]) == seed]
    histories = post_pair_report.load(archive / "histories.npz")
    change = first(*(histories[k] for k in keys))
    parts, layouts, bounds = flank_film.comparison(archive, seed, mode, panels)
    explanation = dict(inputs="Rank inputs differ", sweep="Only the raw sweep differs",
                       history="Earlier only, same inputs", same="Entire prefix identical")
    for row, *_ in parts:
        key = condition, row["layout"], seed
        if key not in keys:
            raise ValueError("wrong flank or stream")
        with np.load(archive / mirror_trial.filename(key)) as z:
            history = post_pair_report.history(speed_loop_trial.trace(z, row["arm"]))
        if not post_pair_report.same_inputs(histories[key], history):
            raise ValueError("not the scored prefix")
        tick = int(history[1][-1, 0])
        row.update(first_difference=change, fork=tick,
                   comparison=f"At {tick / echo_clock.HZ:g} s: " + explanation[pair["layer"]])
    path = out / f"exp396-{mode}-{stream}-{seed}.gif"
    leg_film.render(next(iter(layouts.values())), parts, path, "396", f"{mode.title()} / {stream.title()}",
                    str(seed), layouts=layouts, bounds=bounds, footer=footer, extra_height=46)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=flank_film.trial.MODES)
    parser.add_argument("stream", choices=flank_film.trial.STREAMS)
    parser.add_argument("panels", nargs="+", help="left-native:rank etc.")
    args = parser.parse_args()
    film(args.archive, args.out, args.seed, args.mode, args.stream, args.panels)
