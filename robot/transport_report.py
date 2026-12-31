"""Exp348. Count changed readings, commands and physical outcomes against the uncorrected SpinHold."""
import argparse
from pathlib import Path

from robot import four_post_report, guard_report, region_report, staged_report, transport_trial as trial
from robot import width_pair_report
from robot.mat_replay import write


def changes(groups, events):
    pending = set(groups)
    for r in events:
        key = region_report.key(r)
        pending.remove(key)
        before, after = (groups[key][arm] for arm in ("spinhold", "client"))
        read, action = r["first_read"], r["first_action"]
        if bool(read) != bool(int(r["corrected"])) or action and (not read or int(action) < int(read)):
            raise ValueError("command changed before correction")
        if not action and any(before[k] != after[k] for k in
                              ("seconds", "stop", "contact_s", "touch", "loaded", "hit", "clean", "any_load")):
            raise ValueError("outcome changed without a new command")
        after["effect"] = r
    if pending:
        raise ValueError("missing intervention records")


def timing(sets):
    for (condition, layout), batch in sets.items():
        events = [g["client"]["effect"] for g in batch]
        yield dict(condition=condition, layout=layout, n=len(events),
                   corrected_starts=sum(bool(r["first_read"]) for r in events),
                   changed=sum(bool(r["first_action"]) for r in events),
                   immediate=sum(bool(r["first_read"]) and r["first_read"] == r["first_action"] for r in events),
                   **{k: sum(int(r[k]) for r in events) for k in ("frames", "corrected", "outside")})


def contrasts(sets):
    comparisons = [("client", arm) for arm in trial.ARMS if arm != "client"]
    for row in width_pair_report.intervals(sets, seed=348, contrasts=comparisons, metrics=four_post_report.METRICS):
        batch = sets[row["condition"], row["layout"]]
        k = row["metric"]
        delta = [float(g["client"][k]) - float(g[row["base"]][k]) for g in batch]
        yield dict(**row, increased=sum(d > 0 for d in delta), decreased=sum(d < 0 for d in delta))


def report(out):
    groups = staged_report.index(out, schedule=trial.batches, draw=trial.passage.draw, arms=trial.ARMS)
    sets = staged_report.collect(groups, out)
    changes(groups, guard_report.read(out / "switches.tsv"))
    summary, pairs = staged_report.summarize(sets, trial.ARMS)
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", list(contrasts(sets))),
                       ("timing", list(timing(sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(groups) * len(trial.ARMS), "motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
