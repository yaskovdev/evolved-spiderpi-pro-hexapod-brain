"""Exp394. Show the nested opportunities as they become known to the scorer, not the policy."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import leg_trial, mirror_trial, placement_trial as trial, sight_opportunities as sight, transport_trial


def timeline(draw, left, top, row, tick):
    from robot.echo_clock import HZ
    from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED

    seconds = min(tick // HZ, len(row["slots"]))
    draw.text((left + 6, top), "Search    |    One column per second", fill=INK, font=FONT)
    for j, field in enumerate(sight.STAGES):
        y = top + 22 + j * 20
        draw.text((left + 6, y), field.title(), fill=INK, font=FONT)
        for i, slot in enumerate(row["slots"][:seconds]):
            x = left + 69 + 10 * i
            passed = slot[field + "_ticks" if j < 2 else field]
            copied = field == "raw" and slot["copied"]
            color = GREEN if passed else RED if copied else FAINT
            draw.rectangle((x, y + 2, x + 7, y + 14), fill=color)
    draw.text((left + 6, top + 125), "Green: yes", fill=GREEN, font=FONT)
    draw.text((left + 100, top + 125), "Orange: copied miss", fill=RED, font=FONT)
    if seconds:
        result = row["slots"][seconds - 1]
        detail = f"Decision {seconds}    |    Frame at {result['exposure'] / HZ:.2f} s"
        draw.text((left + 6, top + 147), detail, fill=BLUE, font=FONT)


def film(directory, source, out, seeds):
    leg_trial.controller(directory)
    from robot import guard_report, leg_film, speed_loop_report, staged_film, watch_film

    rows = speed_loop_report.indexed(source / "returns.tsv")
    audits = speed_loop_report.indexed(source / "audit.tsv")
    saved = guard_report.read(out / "slots.tsv")
    parts, models = [], {}
    for seed in seeds:
        key = trial.CONDITION, "pilot", seed
        path = source / mirror_trial.filename(key)
        if sha256(path.read_bytes()).hexdigest() != audits[*key, "still"]["history_sha256"]:
            raise ValueError("not the scored history")
        start, disc, scale, _, _ = trial.inputs(directory, seed)
        room = trial.scene(start, disc, scale, seed, "pilot", "ordinary")
        models[seed] = watch_film.overlay(room)
        row = rows[*key, "spinhold"]
        ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=24)
        with np.load(path) as z:
            track = {k: z["spinhold_" + k] for k in ("q", "initial", "detection", "decision", "error")}
            _, slots = sight.prefix(row, room, track, ages)
            panel = staged_film.panel(models[seed], z, row, prefix=f"{start['walk'].upper()}  {seed}  |  ")
        data = [s for s in saved if int(s["seed"]) == seed and s["arm"] == "spinhold"]
        for s, t in zip(slots, data, strict=True):
            if any(str(value) != t[k] for k, value in s.items()):
                raise ValueError("film and published time line disagree")
        panel[0].update(layout=seed, slots=slots)
        parts.append(panel)
    output = out / f"exp394-{seeds[0]}-{seeds[1]}.gif"
    leg_film.render(models[seeds[0]], parts, output, "394", "First confirmation", "Pilot",
                    layouts=models, footer=timeline, extra_height=173)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seeds", nargs=2, type=int)
    args = parser.parse_args()
    film(args.directory, args.source, args.out, args.seeds)
