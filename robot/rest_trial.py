"""Exp304. Only an additional request to lie down may change the previous experiment's policy.

    NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m robot.rest_trial runs/exp297 runs/exp304
"""
import argparse
from pathlib import Path

import numpy as np

from robot import belief_trial

FIRST = 304000
REGIMES = ("persistent", "measured")
MOVES = ("stock", "slow", "wait", "look")
RULES = ("original", "wide", "choice")


def label(move, rule):
    return move if rule == "original" else f"{move}_{rule}"


class Observer:
    def __init__(self, speeds, execute=None):
        self.speeds = speeds
        self.execute = execute
        self.records = []

    def __call__(self, memory, previous, command, awake):
        from spider.belief_rest import options

        decision = options(memory, previous, command, awake, self.speeds)
        self.records.append(decision)
        return decision[self.execute] if self.execute else np.zeros_like(awake)

    def save(self, log):
        for k in self.records[0]:
            log[k] = np.stack([r[k] for r in self.records])


def stopped(log, rule):
    """The command at the first extra rest is never sent. Nothing after it can affect the score."""
    from spider import belief_return as trial, forage2d

    if rule == "original":
        return log
    stop = log[rule]
    asleep = np.logical_or.accumulate(stop | log["asleep"], axis=0)
    early = stop.any(axis=0)
    at = stop.argmax(axis=0)
    end, end_yaw = log["end"].copy(), log["end_yaw"].copy()
    end[early] = log["pos"][at[early], early]
    end_yaw[early] = log["yaw"][at[early], early]
    changed = log["changed"].copy()
    changed[asleep] = False
    changed[at[early], early] = log["proposed"][at[early], early].any(axis=1)
    out = dict(log, asleep=asleep, end=end, end_yaw=end_yaw, changed=changed,
               pos=np.where(asleep[..., None], end, log["pos"]), yaw=np.where(asleep, end_yaw, log["yaw"]),
               command=np.where(asleep[..., None], 0., log["command"]),
               cost=np.where(asleep, forage2d.LYING_DRAIN / trial.LIFE, log["cost"]))
    for key in ("touch", "impacts", "blows"):
        out[key] = np.where(asleep, 0, log[key])
    return out


def outcomes(seeds, layout, errors, move, log, rule):
    from spider import belief_return as trial

    cut = stopped(log, rule)
    rows = list(trial.score(seeds, layout, errors, label(move, rule), cut))
    belief_trial.entries(rows, cut)
    for i, row in enumerate(rows):
        t = row["seconds"]
        early = t < trial.LIMIT and not log["asleep"][t, i]
        row.update(move=move, rule=rule, extra=int(early), proposed_gap=None, now=None, next_step=None)
        if early:
            row.update(proposed_gap=log["gap"][t, i], now=log["now"][t, i], next_step=log["next_step"][t, i])
    return rows


def check(cut, actual):
    for k in ("asleep", "pos", "yaw", "end", "end_yaw", "command", "cost", "touch", "impacts", "blows"):
        np.testing.assert_array_equal(cut[k], actual[k], err_msg=k)


def simulate(make, speeds, out):
    from robot.mat_replay import write
    from spider import belief_return as trial

    rows = []
    for errors in REGIMES:
        for layout in trial.LAYOUTS:
            for first in range(FIRST, FIRST + trial.COUNT, trial.BATCH):
                seeds = range(first, first + trial.BATCH)
                tracks = {}
                for move in MOVES:
                    observer = Observer(speeds)
                    _, log = trial.run(make, speeds, seeds, layout, errors, move, rest=observer)
                    observer.save(log)
                    tracks[move] = log
                    if move != "stock":
                        belief_trial.paired(tracks["stock"], log)
                    if move == "look":
                        belief_trial.paired(tracks["wait"], log)
                    for rule in RULES:
                        if first == FIRST and layout == "post" and errors == "persistent" and rule != "original":
                            _, executed = trial.run(make, speeds, seeds, layout, errors, move,
                                                    rest=Observer(speeds, rule))
                            check(stopped(log, rule), executed)
                        rows.extend(outcomes(seeds, layout, errors, move, log, rule))
                    np.savez_compressed(out / f"{errors}-{layout}-{first}-{move}.npz", **log)
            print(errors, layout, len(rows), "returns scored", flush=True)
    write(out / "returns.tsv", rows)


def calibration(rows):
    base = {(r["errors"], r["layout"], r["seed"], r["move"]): r for r in rows if r["rule"] == "original"}
    groups = {}
    for r in rows:
        if r["rule"] == "original":
            continue
        old = base[r["errors"], r["layout"], r["seed"], r["move"]]
        if float(r["push"]) > float(old["push"]) or int(r["seconds"]) > int(old["seconds"]):
            raise ValueError("stopping added a step")
        if not int(r["extra"]):
            for k in ("seconds", "push", "belly", "clean", "net"):
                if r[k] != old[k]:
                    raise ValueError(f"changed {k} without an extra stop")
            continue
        p = float(r["now"])
        for band in ("all", "below50" if p < .50 else "50to75" if p < .75 else "75up"):
            key = r["errors"], r["arm"], band
            groups.setdefault(key, []).append([p, int(r["belly"]), int(r["clean"]), int(old["clean"]),
                                               int(old["touch"]) - int(r["touch"])])
    for (errors, arm, band), data in groups.items():
        p, hit, clean, previous, saved = np.asarray(data).T
        yield dict(errors=errors, arm=arm, band=band, extra=len(data), mean=p.mean(), observed=hit.mean(),
                   won=int((clean > previous).sum()), lost=int((clean < previous).sum()), avoided=int(saved.sum()))


def report(out):
    from robot import belief_report, guard_report, mat_replay

    arms = tuple(label(move, rule) for move in MOVES for rule in RULES)
    pairs = {base: ["look_choice"] for base in arms if base != "look_choice"}
    for move in MOVES:
        pairs[move].append(label(move, "wide"))
        if move != "look":
            pairs[move].append(label(move, "choice"))
            pairs[label(move, "wide")].append(label(move, "choice"))
    belief_report.report(out, arms=arms, regimes=REGIMES, first=FIRST, pairs=pairs)
    mat_replay.write(out / "calibration.tsv", list(calibration(guard_report.read(out / "returns.tsv"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        make = belief_trial.stock(args.directory)
        from robot.floor_replay import live_brain

        speeds = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
        args.out.mkdir(parents=True, exist_ok=True)
        simulate(make, speeds, args.out)
    report(args.out)


if __name__ == "__main__":
    main()
