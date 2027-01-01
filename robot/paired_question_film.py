"""Exp430. Capture complete PC walks and show the question only when the robot asks it."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, paired_question_trial as trial, view_route_film as prior


def capture(directory, out, pairs, base, *, rules=None, sample=trial.draw, cases=None):
    from robot import blank_turn_report, blank_turn_trial

    if rules is None:
        rules = trial.policies(out / "rules.tsv")
    saved = blank_turn_report.indexed(out / "returns.tsv") if cases is None else None
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    predict = trial.recheck_trial.models(directory.parent)
    for room, stream, seed, choice in pairs:
        for key, arm, _, name in prior.panels(room, stream, int(seed), base, choice):
            row = saved[room, *key, arm] if cases is None else cases[room, key[1], key[2]][arm]
            target = folder / name
            if target.exists():
                with np.load(target) as z:
                    trace = dict(z)
            else:
                run, _ = trial.view_route_walk.motion(directory, room, key, sample=sample)
                _, trace, _ = trial.motion(run, rules[arm], predict)
            if blank_turn_trial.digest(trace) != row["digest"]:
                raise ValueError(f"changed motion: {name}")
            if not target.exists():
                np.savez_compressed(target, **trace)
            print(name, flush=True)


def question(rule, answer):
    if not answer:
        return ""
    if rule.question == "stepped" and rule.cut == 0:
        return "No step before departure" if answer == "1" else "Stepped before departure"
    op = "<=" if answer == "1" else ">"
    if rule.question == "bearing":
        return f"Bearing {op} {np.degrees(rule.cut):.2f} deg"
    return f"{rule.question} {op} {rule.cut:g}"


def footer(draw, x, y, row, tick):
    from robot import search_menu_film
    from robot.local_film import BLUE, FONT

    search_menu_film.footer(draw, x, y, row, tick)
    if row["question"] and tick >= row["leave"]:
        draw.text((x + 6, y + 63), row["question"], fill=BLUE, font=FONT)


def render(directory, out, pairs, base, *, cases=None, rules=None, sample=trial.draw, study="430", note=None):
    from robot import leg_film, paired_question_report

    if cases is None:
        cases = paired_question_report.collect(directory, out, trial.SEEDS)
    if rules is None:
        rules = trial.policies(out / "rules.tsv")
    for room, stream, seed, choice in pairs:
        parts, models = [], {}
        for key, arm, label, name in prior.panels(room, stream, int(seed), base, choice):
            layout = key[1]
            if layout not in models:
                models[layout] = trial.prior.scene(directory, room, sample=sample)(key).physics()
            case = cases[room, layout, int(seed)]
            r = case[arm]
            text = note(rules[arm], r) if note else question(rules[arm], r["answer"])
            row = dict(r, arm=r["path"] or "spinhold", departure=r["leave"], question=text)
            panel = {arm: row, "offers": case["offers"]}
            parts.append(prior.panel(models[layout], out / "footage" / name, panel, arm, label))
        title = f"{room.title()} / Both / {stream.title()} / {base} vs {choice}"
        target = out / f"exp{study}-{room}-{stream}-{seed}-{base}-{choice}.gif"
        leg_film.render(models[layout], parts, target, study, title, seed, layouts=models, footer=footer,
                        extra_height=87)
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--base", default="retry")
    parser.add_argument("--pair", nargs=4, metavar=("ROOM", "STREAM", "SEED", "POLICY"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    names = trial.policies(args.out / "rules.tsv")
    if args.base not in names or any(choice not in names for _, _, _, choice in args.pair):
        parser.error("expected a frozen search and route policy")
    (capture if args.capture else render)(args.directory, args.out, args.pair, args.base)
