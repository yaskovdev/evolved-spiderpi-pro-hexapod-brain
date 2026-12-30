"""Exp336. Rebuild the decision from the observation prefix before joining it to either outcome."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import cause_report, guard_report, leg_report, leg_trial, menu_trial, post_pair_report as paired
from robot import region_report, return_scan, width_pair, width_pair_trial as trial


def index(out, train):
    groups = {(c, layout, first + i): {} for c, layout, first, n in trial.batches(train) for i in range(n)}
    for r in guard_report.read(out / "returns.tsv"):
        g = groups[region_report.key(r)]
        if r["arm"] in g:
            raise ValueError("duplicate motion")
        g[r["arm"]] = r
    for key, g in groups.items():
        if not {"region", "still"} <= g.keys():
            raise ValueError(f"incomplete start: {key}")
        expected = {"still", "region"} if train else set(trial.CONTROLS)
        ref = g["region"]
        extra = trial.alternative(key[1], ref["bend"])
        if extra:
            expected.add(extra)
        if expected != g.keys():
            raise ValueError(f"wrong action set: {key}")
        if int(g["still"]["touch"]) or float(g["still"]["loaded"]):
            raise ValueError("invalid standing control")
        for r in g.values():
            if any(r[k] != ref[k] for k in ("walk", "distance", "heading", "masked", "ghost", "offset")):
                raise ValueError("unpaired start")
        if extra and any(ref[k] != g[extra][k] for k in ("goal", "scan_s", "used", "gap", "intrusion_cm")):
            raise ValueError("unpaired look or goal")
    return groups


def audit(out, groups):
    leg_report.audit([r for g in groups.values() for r in g.values()], out)
    histories = {}
    for key, g in groups.items():
        c, layout, seed = key
        with np.load(out / f"{c}-{layout}-{seed}.npz") as z:
            traces = {a: {k: z[f"{a}_{k}"] for k in ("signal", "decision", "action", "q")} for a in g if a != "still"}
        for a, b in combinations(traces, 2):
            if {a, b} & {"stock", "slow"}:
                leg_trial.match(traces[a], traces[b])
            else:
                menu_trial.match(traces[a], traces[b])
        if g["region"]["bend"]:
            histories[key] = history = paired.history(traces["region"])
            for a in traces.keys() - set(trial.CONTROLS):
                if not paired.same_inputs(history, paired.history(traces[a])):
                    raise ValueError("different evidence at the decision")
    paired.save(out / "departures.npz", histories)
    print(len(groups), "checked starts,", len(histories), "departures", flush=True)


def replay(history, predictor=None):
    reports, views, _ = history
    return cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                               views[-1, 11:13], width_pair.Scan(None, predictor))


def decisions(out, groups, verify):
    if verify:
        audit(out, groups)
    histories = paired.load(out / "departures.npz")
    if histories.keys() != {k for k, g in groups.items() if g["region"]["bend"]}:
        raise ValueError("incorrect set of departures")
    for key, g in groups.items():
        if key not in histories:
            yield key, None, None
            continue
        scan, bend = replay(histories[key])
        ref = g["region"]
        if scan.full != float(ref["bend"]) or scan.goal != int(ref["goal"]):
            raise ValueError(f"unreproduced Region: {key}")
        if (scan.inputs is not None) != trial.eligible(ref["bend"]):
            raise ValueError(f"wrong width eligibility: {key}")
        alt = trial.alternative(key[1], ref["bend"])
        if alt and float(g[alt]["bend"]) != bend:
            raise ValueError(f"unreproduced {alt}: {key}")
        yield key, histories[key], scan.inputs


def train(out, verify):
    groups = index(out, True)
    keys, features, delta = [], [], []
    for key, _, x in decisions(out, groups, verify):
        if x is not None:
            g = groups[key]
            keys.append(key[2])
            features.append(x)
            delta.append([int(g["simple"][k]) - int(g["region"][k]) for k in region_report.METRICS])
    x, y = np.asarray(features), np.asarray(delta)
    if not np.isfinite(x).all() or x.shape != (len(keys), width_pair.FEATURES["pair"]):
        raise ValueError("invalid training data")
    for method in width_pair.FEATURES:
        width_pair.Predictor(x, y, method)
    np.savez_compressed(out / "training.npz", seeds=keys, x=x, delta=y)
    print(len(keys), "different widths,", y.sum(axis=0), "net touch, hit, clean from narrowing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="training returns and histories")
    parser.add_argument("--audit", action="store_true", help="rescore 500 Hz outcomes and extract observations")
    args = parser.parse_args()
    train(args.out, args.audit)
