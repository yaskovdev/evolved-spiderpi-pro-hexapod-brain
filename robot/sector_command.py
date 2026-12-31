"""Exp400. Change the last one or two sector reports, not the path on which they arrived."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from robot import blind_goal, clutter_trial, leg_trial, paired_replay, range_forecast, sector_blocks
from robot import sector_replay as replay

DRAWS = 128
MODES = ("now", "past", "two", "crossed")
MODELS = (*range_forecast.MODELS, "max")
METRICS = ("change", "error", "energy", "new_rest", "lost_rest")


def controller(make, folder, n):
    settings = json.loads((folder / "settings.json").read_text())
    stock = json.loads((folder.parent / "a1/settings.json").read_text())
    modes = dict(SPIDER_LOCAL_MAT="sight", SPIDER_STEP_GUARD="narrow") if folder.name.startswith("b") else {}
    stock["arm"] = "B" if modes else "A"
    stock["env"].update(modes)
    if settings != stock:
        raise ValueError("unmatched controller settings")
    for key in ("SPIDER_LOCAL_MAT", "SPIDER_STEP_GUARD"):
        os.environ.pop(key, None)
    os.environ.update(modes)
    return make(n)


def sent(decided):
    action = decided[:, :4].copy()
    lie = action[:, 3] > 0.
    action[lie, :3] = 0.
    action[:, 3] = lie
    return action


def inputs(records, start):
    previous = np.zeros(3)
    for r in paired_replay.odometry(records, start):
        yield previous, paired_replay.observation(r)
        previous = np.array(r["command"])


def advance(brain, step, walls):
    previous, reading = step
    brain.previous[:] = previous
    n = len(walls)
    observation = {k: np.repeat(v, n, axis=0) if isinstance(v, np.ndarray) else v for k, v in reading.items()}
    observation["walls"] = walls.copy()
    return brain(observation)


def recorded(folder, make, real):
    from robot import paired_report

    records = list(blind_goal.records(folder))
    _, log = paired_report.decisions(folder)
    np.testing.assert_array_equal(real, [r["walls"] for r in records])
    checks = []
    for clock, start in blind_goal.align(records).items():
        brain = controller(make, folder, 1)
        steps = list(inputs(records, start))
        for j, (step, row) in enumerate(zip(steps, log, strict=True)):
            decision = advance(brain, step, real[j:j + 1])
            command = sent(decision)[0]
            error = max(np.abs(decision[0, :4] - row["decided"][:4]).max(),
                        np.abs(command - [*row["command"], row["lie"]]).max())
            if not error < .01:
                raise ValueError(f"unreproduced command: {folder.name} {clock} {j + 1}")
            checks.append(dict(walk=folder.name, clock=clock, decision=j + 1, error=error,
                               turn=command[0], forward=command[1], side=command[2], rest=int(command[3])))
        if clock == "middle":
            primary = steps
    return primary, checks


def replacements(real, reports, j, paired):
    current = reports[:, j]
    if not np.isfinite(current).all():
        raise ValueError("no reference for current exposure")
    yield "now", None, current
    if paired:
        before = reports[:, j - 1]
        if not np.isfinite(before).all() or len(before) % 2:
            raise ValueError("cannot cross consecutive exposures")
        yield "past", before, np.broadcast_to(real[j], current.shape)
        yield "two", before, current
        yield "crossed", np.roll(before, len(before) // 2, axis=0), current


def branch(states, steps, j, before, current):
    earlier, latest = states
    state = deepcopy(latest if before is None else earlier)
    if before is not None:
        advance(state, steps[j - 1], before)
    # Even if the fork disagreed, the recorded command moved the robot to this exposure.
    return sent(advance(state, steps[j], current))


def loss(commands, actual):
    if not np.isfinite(commands).all() or not np.isfinite(actual).all():
        raise ValueError("missing command")
    difference = np.abs(commands - actual).max(axis=1)
    energy = np.linalg.norm(commands - actual, axis=1).mean() - pdist(commands).sum() / len(commands) ** 2
    return dict(change=(difference > .10).mean(), error=difference.mean(), energy=energy,
                new_rest=(commands[:, 3] > actual[3]).mean(), lost_rest=(commands[:, 3] < actual[3]).mean())


def forecasts(room, poses, bank, walk, real):
    from spider import forage2d

    seeds = range(room.seed, room.seed + DRAWS)
    tape, sources = range_forecast.donor_tape(bank, walk, seeds, len(real))
    bursts = np.stack([clutter_trial.interference(i)[:len(real)] for i in seeds])
    q = poses[replay.PRIMARY]
    native = next(x for mode, _, x in replay.generate(room, {replay.PRIMARY: q}, count=DRAWS) if mode == "each")
    reports = range_forecast.forecasts(native, bursts, tape)
    reports["max"] = np.full_like(native, forage2d.WALL_REACH)
    return reports, sources


def scalar(make, steps, real, forecasts, mode, j, draw):
    """Replay from the start, without a saved state or a batched fork."""
    brain = make(1)
    for k in range(j + 1):
        walls = real[k]
        if k == j and mode != "past":
            walls = forecasts[draw, k]
        if k == j - 1 and mode != "now":
            other = (draw + DRAWS // 2) % DRAWS if mode == "crossed" else draw
            walls = forecasts[other, k]
        brain.previous[0] = steps[k][0]
        command = brain(dict(steps[k][1], walls=walls[None].copy()))
    return sent(command)[0]


def trials(make, folder, steps, actual, real, valid, reports):
    brain = controller(make, folder, DRAWS)
    latest = None
    for j, step in enumerate(steps):
        earlier, latest = latest, deepcopy(brain)
        base = sent(advance(brain, step, np.broadcast_to(real[j], (DRAWS, 7))))
        np.testing.assert_allclose(base, np.broadcast_to(actual[j], base.shape), atol=1e-12, rtol=0.)
        if j == 0 or not valid[j]:
            continue
        pair = valid[j - 1]
        key = dict(walk=folder.name, decision=j + 1, pair=int(pair))
        for name, action in (("still", np.zeros(4)), ("previous", np.r_[step[0], 0.])):
            commands = np.tile(action, (DRAWS, 1))
            yield dict(**key, model=name, mode="control", checked=None, **loss(commands, actual[j])), commands
        for i, name in enumerate(MODELS):
            for mode, before, current in replacements(real, reports[name], j, pair):
                commands = branch((earlier, latest), steps, j, before, current)
                draw = (17 * j + 7 * i + 31 * MODES.index(mode)) % DRAWS
                reference = scalar(make, steps, real, reports[name], mode, j, draw)
                np.testing.assert_allclose(reference, commands[draw], atol=1e-12, rtol=0.)
                yield dict(**key, model=name, mode=mode, checked=draw, **loss(commands, actual[j])), commands


def measure(root):
    make = leg_trial.controller(root / "exp297")
    bank = sector_blocks.library(root / "exp297")
    cases, checks = [], []
    for walk, room, real, poses in replay.observed(root):
        folder = root / "exp297" / walk
        np.testing.assert_array_equal(real, bank[walk])
        steps, log = recorded(folder, make, real)
        checks.extend(log)
        actual = np.array([[r[k] for k in ("turn", "forward", "side", "rest")] for r in log if r["clock"] == "middle"])
        cases.append((folder, room, real, poses, steps, actual))
    for clock in blind_goal.CLOCKS:
        rows = [r for r in checks if r["clock"] == clock]
        if len(rows) != 121 or sum(r["rest"] for r in rows) != 2:
            raise ValueError("incomplete decision replay")

    scores, commands, donors, sectors = [], [], [], {}
    for folder, room, real, poses, steps, actual in cases:
        reports, sources = forecasts(room, poses, bank, folder.name, real)
        donors.extend(sources)
        valid = np.isfinite(poses[replay.PRIMARY][:, 0])
        sectors[folder.name] = np.stack([reports[m] for m in MODELS])
        for row, draws in trials(make, folder, steps, actual, real, valid, reports):
            scores.append(row)
            commands.append(draws)
        print(folder.name, "verified through", len(scores), "command distributions", flush=True)
    return scores, np.stack(commands), checks, donors, sectors


def by_walk(scores):
    groups = defaultdict(list)
    for r in scores:
        if r["mode"] in ("now", "control"):
            groups["all", r["walk"], r["model"], r["mode"]].append(r)
        if r["pair"]:
            groups["paired", r["walk"], r["model"], r["mode"]].append(r)
    for (scope, walk, model, mode), rows in groups.items():
        yield dict(scope=scope, walk=walk, model=model, mode=mode, n=len(rows),
                   **{k: np.mean([r[k] for r in rows]) for k in METRICS})


def summary(walks):
    groups = defaultdict(dict)
    for r in walks:
        groups[r["scope"], r["model"], r["mode"]][r["walk"]] = r
    for (scope, model, mode), group in groups.items():
        if set(group) != {f"{a}{p}" for a in "ab" for p in range(1, 7)}:
            raise ValueError("incomplete walk set")
        for arms in ("a", "b", "ab"):
            def pairs(name, method, metric):
                rows = groups[scope, name, method]
                return np.array([np.mean([rows[f"{arm}{p}"][metric] for arm in arms]) for p in range(1, 7)])

            energy = pairs(model, mode, "energy")
            wins = {}
            for other in ("native", "tape", "max"):
                wins["vs_" + other] = (energy < pairs(other, mode, "energy")).sum() if mode != "control" else None
            gap = up = down = None
            if mode == "two":
                diff = pairs(model, mode, "change") - pairs(model, "crossed", "change")
                gap, up, down = diff.mean(), (diff > 0).sum(), (diff < 0).sum()
            yield dict(scope=scope, arms=arms, model=model, mode=mode,
                       n=sum(r["n"] for walk, r in group.items() if walk[0] in arms),
                       **{k: pairs(model, mode, k).mean() for k in METRICS}, **wins,
                       two_minus_crossed=gap, up=up, down=down)


def main(root, out):
    scores, commands, checks, donors, sectors = measure(root)
    from robot.mat_replay import write

    walks = list(by_walk(scores))
    means = list(summary(walks))
    if (commands.shape != (93 * 8 + 86 * 18, DRAWS, 4)
            or any(r["n"] != (93 if r["scope"] == "all" else 86) for r in means if r["arms"] == "ab")):
        raise ValueError("different comparison sample")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("checks", checks), ("scores", scores), ("walks", walks), ("summary", means),
                       ("donors", donors)):
        write(out / f"{name}.tsv", rows)
    np.savez_compressed(out / "draws.npz", commands=commands, models=MODELS, **sectors)
    for r in means:
        if r["scope"] == "paired" and (r["mode"] in ("two", "control") or r["model"] == "bounded"):
            print(r["arms"], r["model"], r["mode"], r["n"], *(round(r[k], 6) for k in METRICS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs with exp297 and exp317")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
