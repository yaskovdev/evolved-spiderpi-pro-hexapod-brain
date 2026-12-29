"""Exp276: precommit to one direction using exp275's conditional predictions, then unmask just that echo."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from robot import fork_replay as fork, mat_replay as replay
from spider import forage2d, world2d

ANGLES = np.radians([0., 45., -45.])
SECONDS, LIFE = 2., 600.


def directions(predictions, coin):
    gap = np.abs(predictions[0] - predictions[1])
    gap = np.where(np.isfinite(gap), gap, -np.inf)
    return dict(none=np.full(len(gap), -1), ahead=np.zeros(len(gap), int), random=coin,
                turn=1 + gap[:, 1:].argmax(axis=1), best=gap.argmax(axis=1))


def observe(predictions, echoes, selected):
    q = np.arange(len(selected))
    reading = np.where(selected >= 0, echoes[q, selected], np.nan)
    predicted = [p[q, selected, None] for p in predictions]
    choice, lead, _ = fork.decide(predicted, reading[:, None])
    return reading, choice, lead


def cost(selected):
    commands = np.zeros((len(selected), 3))
    commands[:, 0] = np.where(selected > 0, ANGLES[selected], 0.) / (world2d.TURN * SECONDS)
    return forage2d.drain(commands) * SECONDS / LIFE


def sensor(positions, stressed):
    rng = np.random.default_rng([276, 1])
    noise = np.random.default_rng([276, 2])
    echoes = fork.echo(positions, ANGLES, fork.box(replay.SEEDS), rng,
                       0.15 if stressed else world2d.SONAR_DROPOUT)
    replaced = (noise.random(echoes.shape) < 0.10) & stressed
    return np.where(replaced, noise.uniform(0.3, 3.8, echoes.shape), echoes), replaced


def results(rows, predictions, choices, case, stressed):
    positions = np.array([json.loads(r["actual"]) for r in rows])
    echoes, replaced = sensor(positions, stressed)
    correct = "old" if case == "return" else "new"
    for policy, selected in choices.items():
        observed, decision, lead = observe(predictions, echoes, selected)
        budgets = cost(selected)
        for q, seed in enumerate(replay.SEEDS):
            k = selected[q]
            yield dict(seed=seed, case=case, stress=int(stressed), policy=policy,
                       angle=int(np.degrees(ANGLES[k])) if k >= 0 else None,
                       old=fork.values(predictions[0][q]), new=fork.values(predictions[1][q]),
                       measured=observed[q] if k >= 0 else None, replaced=int(k >= 0 and replaced[q, k]),
                       decision=decision[q], lead=lead[q], right=int(decision[q] == correct),
                       wrong=int(decision[q] not in (correct, "open")), turn=int(k > 0), spent=budgets[q],
                       back=budgets[q] if k > 0 else 0.)


def paired(rows, names, stressed):
    draw = np.random.default_rng(276).integers(0, len(replay.SEEDS), (10000, len(replay.SEEDS)))
    groups = {key: [r for r in rows if r["policy"] == key and r["stress"] == stressed] for key in names}
    right = {key: np.array([r["right"] for r in g]).reshape(2, -1) for key, g in groups.items()}
    for name, group in groups.items():
        gain = (right[name] - right["random"]).mean(axis=0)
        lo, hi = np.percentile(gain[draw].mean(axis=1), [2.5, 97.5])
        good = sum(r["right"] for r in group)
        bad = sum(r["wrong"] for r in group)
        yield dict(stress=int(stressed), policy=name, correct=good, wrong=bad, open=len(group) - good - bad,
                   turns=sum(r["turn"] for r in group), gain=gain.mean(), low=lo, high=hi,
                   spent=np.mean([r["spent"] for r in group]), back=np.mean([r["back"] for r in group]))


def run(table, out):
    with table.open() as f:
        source = list(csv.DictReader(f, delimiter="\t"))
    cases = {case: [r for r in source if r["case"] == case] for case in ("return", "twin")}
    for a, b, seed in zip(*cases.values(), replay.SEEDS, strict=True):
        if int(a["seed"]) != seed or any(a[k] != b[k] for k in ("seed", "reference", "old_state", "new_state")):
            raise ValueError("expected exp275's matched trials with identical priors")
    reference = np.array([json.loads(r["reference"]) for r in cases["return"]])
    candidates = [np.array([json.loads(r[key])[:2] for r in cases["return"]]) for key in ("old_state", "new_state")]
    predictions = [fork.forecast(reference, pos, ANGLES) for pos in candidates]
    coin = np.random.default_rng(276).integers(1, 3, len(replay.SEEDS))
    choices = directions(predictions, coin)
    rows, totals = [], []
    for stressed in (False, True):
        for case, group in cases.items():
            rows.extend(results(group, predictions, choices, case, stressed))
        totals.extend(paired(rows, choices, stressed))
    out.mkdir(parents=True, exist_ok=True)
    replay.write(out / "probes.tsv", rows)
    replay.write(out / "totals.tsv", totals)
    for row in totals:
        print(*(row[k] for k in ("stress", "policy", "correct", "wrong", "open", "turns")),
              f"vs random {row['gain']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")
    print("still", SECONDS / LIFE, "lie", forage2d.LYING_DRAIN * SECONDS / LIFE,
          "turn", cost(np.array([1]))[0], "reference including return", 8 * cost(np.array([1]))[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.controls, args.out)
