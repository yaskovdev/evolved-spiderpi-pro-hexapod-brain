"""Exp303: all starts count, and the layouts of a seed travel together in the paired bootstrap."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report
from robot.mat_replay import write
from spider import belief_return as trial, forage2d

COUNTS = ("confirmed", "timeout", "touch", "belly", "clean", "blows", "arrived", "clean_entry", "passed")
MEANS = ("seconds", "push", "changed", "avoids", "mat_checks", "path_checks", "taken", "spent", "net", "fitness")
METRICS = ("touch", "belly", "clean", "confirmed", "timeout", "push", "seconds", "net")


def groups(rows, errors):
    result = {}
    for arm in trial.ARMS:
        parts = []
        for layout in trial.LAYOUTS:
            sample = [r for r in rows if (r["errors"], r["arm"], r["layout"]) == (errors, arm, layout)]
            if [int(r["seed"]) for r in sample] != list(range(trial.FIRST, trial.FIRST + trial.COUNT)):
                raise ValueError(f"unpaired {errors} {arm} {layout}")
            keys = (*COUNTS, *MEANS, "distance", "heading", "offset", "hidden", "ghost")
            part = {k: np.array([float(r[k]) for r in sample]) for k in keys}
            np.testing.assert_array_equal(part["clean"], part["belly"] * (1 - part["touch"]))
            np.testing.assert_array_equal(part["timeout"], part["seconds"] == trial.LIMIT)
            np.testing.assert_array_equal(part["touch"], part["push"] > 0)
            np.testing.assert_array_equal(part["arrived"], part["belly"] + part["passed"])
            assert (part["clean"] <= part["clean_entry"]).all()
            assert not (part["timeout"] * part["belly"]).any()
            parts.append(part)
        result[arm] = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
        for k in ("distance", "heading", "offset", "hidden", "ghost"):
            np.testing.assert_array_equal(result[arm][k], result["stock"][k])
    return result


def summary(data):
    return dict(n=data["touch"].size, **{k: int(data[k].sum()) for k in COUNTS},
                **{k: data[k].mean() for k in MEANS}, charged=int((data["taken"] > 0.).sum()))


def report(directory):
    rows = guard_report.read(directory / "returns.tsv")
    if len(rows) != len(trial.ARMS) * len(trial.LAYOUTS) * len(trial.ERRORS) * trial.COUNT:
        raise ValueError("unexpected number of returns")
    totals, contrasts, faults = [], [], []
    for errors in trial.ERRORS:
        block = groups(rows, errors)
        for layout, places in (("all", slice(None)), ("clear", [0]), ("post", [1]), ("wall", [2])):
            for start, seeds in (("all", slice(None)), ("short", slice(None, None, 2)), ("long", slice(1, None, 2))):
                tag = dict(errors=errors, layout=layout, start=start)
                subset = {}
                for arm, data in block.items():
                    d = {k: v[places, seeds] for k, v in data.items()}
                    subset[arm] = d
                    row = summary(d)
                    totals.append(dict(**tag, arm=arm, **row))
                    if layout == start == "all":
                        print(errors, arm, *(f"{k} {row[k]:.4g}" for k in (*COUNTS, "seconds", "push", "net")))
                    if errors == "persistent" and layout != "all" and start == "all":
                        for hidden in (0, 1):
                            for ghost in (0, 1):
                                mask = (d["hidden"] == hidden) & (d["ghost"] == ghost)
                                if mask.any():
                                    part = {k: v[mask] for k, v in d.items()}
                                    faults.append(dict(layout=layout, arm=arm, hidden=hidden, ghost=ghost,
                                                       **summary(part)))
                if layout != "all" and start != "all":
                    continue
                for i, base in enumerate(trial.ARMS[:-1]):
                    for r in guard_report.paired(subset, METRICS, arms=trial.ARMS[i + 1:], base=base):
                        contrasts.append(dict(**tag, base=base, **r))
    write(directory / "summary.tsv", totals)
    write(directory / "contrasts.tsv", contrasts)
    write(directory / "faults.tsv", faults)
    print("standing", -trial.LIMIT / trial.LIFE, "lying", -trial.LIMIT * forage2d.LYING_DRAIN / trial.LIFE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
