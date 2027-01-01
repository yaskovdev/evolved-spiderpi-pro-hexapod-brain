"""Exp426. Rebuild eligibility and inputs without the simulator's fork flags or any outcomes."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot import flank_trial, leg_trial, post_visibility


def replay(make, history):
    from robot import branch_readings, rank_routes, return_walk

    # Only the prefix is recorded. No choice at the final reading can affect its inputs.
    neutral = np.zeros((len(rank_routes.MENU), len(rank_routes.TARGETS)))
    scan = branch_readings.Scan(return_walk.SPEEDS, flank_trial.SECONDS, "update", lambda _: neutral)
    return replay_scan(make, history, scan, finished=lambda: scan.observation is not None)


def replay_scan(make, history, scan, *, finished=None, fell=False):
    from robot import echo_clock, return_scan, return_walk
    from spider import belief_return, belief_step, forage2d

    reports, views, commands = history
    hz = return_walk.HZ
    teacher = make(1)
    pose = return_walk.live_brain.Pose()
    battery = np.array([.60])
    sent = np.zeros(3)
    # A fall ends the walk just after its last command, before the next poll.
    if len(reports) != (len(commands) - int(fell)) // echo_clock.EVERY + 1:
        raise ValueError("incomplete polling clock")
    positions = []
    targets = []
    recovered = np.zeros_like(commands)
    for i, (_, _, yaw, echo) in enumerate(reports):
        tick = i * echo_clock.EVERY
        if tick:
            pose.walked(sent, pose.heading, yaw, 1. / return_scan.RATE)
        positions.append(pose.pos.copy())
        sample = (*pose.pos, yaw, echo)
        scan.polls.append(sample)
        if scan.records and scan.records[-1]["scan"][0]:
            scan.buffer.append(sample)
        if tick % hz or not tick or tick // hz > len(views):
            continue
        t = tick // hz - 1
        d = views[t]
        if d[0] != tick or (finished is not None and finished()):
            raise ValueError("wrong view time or history continued past the fork")
        battery -= forage2d.drain(sent) / belief_return.LIFE
        state = SimpleNamespace(pos=pose.pos[None], yaw=np.array([yaw]))
        senses = (np.array([echo]), d[None, 4:11], d[1:2].astype(bool), d[2:3], d[3:4])
        o = belief_return.observation(t, state, battery, np.zeros(1, bool), senses)
        previous = teacher.previous.copy()
        proposed = teacher(o)
        action, _ = scan.decide(o, teacher, previous, proposed)
        targets.append(belief_step.confirmed(teacher.memory)[0][0])
        if tick < len(commands):
            belief_return.sent(teacher, o, previous, action)
            sent = action[0].copy()
            recovered[tick:tick + hz] = sent
    np.testing.assert_array_equal(positions, reports[:, :2])
    np.testing.assert_array_equal(recovered, commands)
    np.testing.assert_array_equal(targets, views[:, 11:13])
    return scan


def inputs(directory):
    make = leg_trial.controller(directory)
    from robot import branch_readings, early_branch_report, guard_report, post_pair_report
    from robot import region_report, return_body, shared_trial

    source = directory.parent / "exp425"
    rows = early_branch_report.index(guard_report.read(source / "online.tsv"))
    expected = {k for k in shared_trial.keys() if k[0] == "view-mid-both"}
    observations = {}
    for room in post_visibility.ROOMS:
        histories = post_pair_report.load(source / f"{room}-online.npz")
        if histories.keys() != expected:
            raise ValueError(f"missing or extra histories: {room}")
        for key, history in histories.items():
            tag = room, *key[1:]
            scan = replay(make, history)
            row = rows.pop(tag)
            leave = (scan.leave + 1) * return_body.HZ if scan.leave is not None else 0
            if (region_report.key(row) != key or leave != int(row["departure"] or 0)
                    or bool(scan.lateral) != int(row["step"])):
                raise ValueError(f"wrong search or departure: {tag}")
            if scan.observation is not None:
                for x, y in zip(scan.observation, branch_readings.replay(history, leave), strict=True):
                    np.testing.assert_array_equal(x, y, err_msg=str(tag))
                observations[tag] = scan.observation
        print(room, sum(k[0] == room for k in observations), "decisions from replay", flush=True)
    if rows:
        raise ValueError("missing start")
    return observations


def choose(scores):
    clear, hit, clean, load = scores.T
    better = (clear > clear[0]) & (hit >= hit[0]) & (clean > clean[0]) & (load >= load[0])
    better[0] = True
    return int(np.argmax(np.where(better, clean, -np.inf)))


def predict(data, method, x):
    import torch
    from torch.nn import functional as F
    from robot import rank_fit

    z = torch.from_numpy((x - data[f"{method}_mean"]) / data[f"{method}_scale"])
    probabilities = []
    for seed in rank_fit.SEEDS:
        params = [torch.from_numpy(data[f"{method}_{seed}_{i}"]) for i in range(6)]
        first = F.silu(F.linear(z, *params[:2]))
        second = F.silu(F.linear(first, *params[2:4]))
        probabilities.append(torch.sigmoid(F.linear(second, *params[4:])))
    return torch.stack(probabilities).mean(dim=0).numpy()


def check(out, observations):
    import torch
    from robot import branch_readings as b, guard_report, rank_routes

    torch.set_num_threads(1)
    keys = list(observations)
    choices = guard_report.read(out / "choices.tsv")
    with np.load(out / "scores.npz") as saved:
        np.testing.assert_array_equal(saved["keys"], keys)
        np.testing.assert_array_equal(saved["menu"], rank_routes.MENU)
        np.testing.assert_array_equal(saved["targets"], ("clear", "hit", "clean", "any_load"))
        np.testing.assert_array_equal(saved["methods"], b.METHODS)
        scores = saved["scores"]
    for key, row in zip(keys, choices, strict=True):
        if key != (row["room"], row["layout"], int(row["seed"])):
            raise ValueError("choice order differs from replay")
    draws = np.array(sorted(flank_trial.SEEDS))
    np.random.default_rng(426).shuffle(draws)
    worst = np.zeros(len(b.METHODS))
    for fold, reserved in enumerate(draws.reshape(8, 16)):
        test = np.isin([k[2] for k in keys], reserved)
        held = np.flatnonzero(test)
        with np.load(out / f"fold-{fold}.npz") as data:
            np.testing.assert_array_equal(data["held_out"], reserved)
            np.testing.assert_array_equal(data["training"], np.array(keys)[~test])
            for j, method in enumerate(b.METHODS):
                x = np.stack([b.design(v, method) for v in observations.values()])
                np.testing.assert_array_equal(data[f"{method}_mean"], x[~test].mean(axis=(0, 1)))
                np.testing.assert_array_equal(data[f"{method}_scale"], np.maximum(.05, x[~test].std(axis=(0, 1))))
                values = predict(data, method, x[test])
                np.testing.assert_allclose(values, scores[test, j], atol=1e-12, rtol=0.)
                worst[j] = max(worst[j], np.max(abs(values - scores[test, j])))
                for i, forecast in zip(held, values, strict=True):
                    if int(choices[i]["fold"]) != fold or choices[i][method] != rank_routes.MENU[choose(forecast)]:
                        raise ValueError(f"wrong fold or selection: {keys[i]} {method}")
    print(len(keys) * len(b.METHODS), "choices matched, largest absolute probability error", max(worst))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--locked", type=Path, help="also check held-out probabilities and choices in this folder")
    args = parser.parse_args()
    examples = inputs(args.directory)
    if args.locked:
        check(args.locked, examples)
