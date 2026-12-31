"""Exp328. Check what changed before motion diverged and score all attempted returns."""
import argparse
from functools import lru_cache
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from robot import bend_report, echo_clock, guard_report, leg_report, leg_trial, search_report, search_trial
from robot import persistence_trial as trial, view_persistence as persistence
from robot.mat_replay import write
from spider import forage2d


@lru_cache(maxsize=240)
def clocks(seed, seconds=40):
    rng = np.random.default_rng([seed, 1, 303])
    coins = np.random.default_rng([seed, 328])
    values = []
    for _ in range(seconds):
        values.append((rng.random(), coins.random(), *rng.normal(size=2)))
        rng.normal(size=forage2d.WALL_RAYS)
    return np.asarray(values)


def detections(model, seed, log, decisions, *, errors=None, initial=None):
    """Reconstruct both the copy decision and the noisy measurement, independently of Detector."""
    simulated = decisions[decisions[:, 0] > 0]
    if len(log) != len(simulated):
        raise ValueError("wrong number of simulated views")
    draws = clocks(seed, max(40, len(log)))[:len(log)]
    np.testing.assert_array_equal(log[:, 3:5], draws[:, :2])
    raw = np.zeros(len(log), bool)
    for i in np.flatnonzero(log[:, 0]):
        earlier = np.flatnonzero(log[:i, 0])[::-1]
        nearest, probability = -1, 0.
        if model != "independent" and (len(earlier) or initial is not None):
            points = log[earlier, 1:3]
            if initial is not None:
                points = np.vstack((points, initial[:2]))
            offsets = (points - log[i, 1:3]) / [np.radians(28.), .3]
            d = np.linalg.norm(offsets, axis=1) if model == "view" else np.zeros(len(points))
            j = np.argmin(d)
            nearest = earlier[j] if j < len(earlier) else persistence.INITIAL
            probability = .9 * max(0., 1. - d.min())
        copied = draws[i, 1] < probability
        raw[i] = draws[i, 0] > .45
        if copied:
            raw[i] = initial[2] if nearest == persistence.INITIAL else raw[nearest]
        if (log[i, 5] != nearest or abs(log[i, 6] - probability) > 1e-12 or log[i, 7] != copied):
            raise ValueError("wrong earlier view or mixing probability")
    np.testing.assert_array_equal(raw, log[:, -1])
    if log[log[:, 0] == 0, 7].any():
        raise ValueError("copied an ineligible view")
    if errors is None:
        errors = draws[:, 2:]
    angle = log[:, 1] + math.radians(4.) * errors[:, 0]
    distance = log[:, 2] * (1. + .08 * errors[:, 1])
    usable = raw & (np.abs(angle) < forage2d.FIELD) & (distance < 2.) & (distance * np.cos(angle) >= .6)
    np.testing.assert_allclose(simulated[:, 1:4], np.column_stack((usable, angle * usable, distance * usable)),
                               rtol=0., atol=1e-12)
    return dict(eligible=int(log[:, 0].sum()), copied=int(log[:, 7].sum()), raw=int(raw.sum()),
                usable=int(usable.sum()))


def prefix(a, b):
    x, y = a["action"], b["action"]
    n = min(len(x), len(y))
    diffs = np.flatnonzero((x[:n, :3] != y[:n, :3]).any(axis=1))
    end = int(diffs[0]) if len(diffs) else n
    changed = bool(len(diffs) or len(x) != len(y))
    np.testing.assert_array_equal(a["q"][:end + 1], b["q"][:end + 1])
    k = end // echo_clock.EVERY + 1
    np.testing.assert_array_equal(a["signal"][:k], b["signal"][:k])
    u, v = (z["decision"][z["decision"][:, 0] <= end] for z in (a, b))
    np.testing.assert_array_equal(u[:, [0, *range(4, 11)]], v[:, [0, *range(4, 11)]])
    reports = u[(u[:, 1:4] != v[:, 1:4]).any(axis=1), 0]
    count = (u[:, 0] > 0).sum()
    np.testing.assert_array_equal(a["detection"][:count, :5], b["detection"][:count, :5])
    if changed and not len(reports):
        raise ValueError("motion changed without a changed disc report")
    return int(reports[0]) if len(reports) else None, end if changed else None


def hold(a, b):
    end = leg_trial.match(a, b)
    if end == len(a["action"]) == len(b["action"]):
        return None
    if end >= min(len(a["action"]), len(b["action"])):
        raise ValueError("hold changed a stop before changing a turn")
    i, = np.flatnonzero(a["decision"][:, 0] == end)
    np.testing.assert_array_equal(a["views"][:i + 1], b["views"][:i + 1])
    if (not b["probe"][end] or not b["decision"][i, 1] or not a["action"][end, 0]
            or b["action"][end, :3].any()):
        raise ValueError("not a hold on a usable sighting")
    return int(end)


def check(rows, prior):
    old = {(r["condition"], r["layout"], r["seed"], r["arm"]): r for r in guard_report.read(prior / "returns.tsv")}
    count = 0
    for r in rows:
        model, facing = r["condition"].split("-")
        if model == "independent" and r["arm"] not in persistence.PARENTS:
            original = old[facing, r["layout"], r["seed"], r["arm"]]
            if dict(r, condition=facing) != original:
                raise ValueError(f"changed exp324 result: {r['seed']} {r['arm']}")
            count += 1
        expected = search_trial.rotation(int(r["seed"])) if facing == "rotated" else 0
        if int(r["rotation"]) != expected or int(r["confirmed"]) != bool(r["mark_tick"]):
            raise ValueError("incorrect orientation or mark")
        if r["arm"] == "still" and (float(r["loaded"]) or int(r["touch"])):
            raise ValueError("nonzero standing outcome")
        if r["arm"] in trial.SEARCH and int(r["moved_before"]):
            raise ValueError("translation during acquisition")
    if count != 1920:
        raise ValueError("missing exp324 comparisons")
    print(count, "exp324 outcomes reproduced")


def audit(groups, out):
    sensors, switches = [], []
    for condition, layout, seed in groups:
        if not condition.startswith("independent-"):
            continue
        facing = condition.split("-")[1]
        traces = {}
        for model in persistence.MODELS:
            c = f"{model}-{facing}"
            group = groups[c, layout, seed]
            if len({group[arm]["trigger_tick"] for arm in trial.SEARCH}) != 1:
                raise ValueError("different intervention times")
            with np.load(out / f"{c}-{layout}-{seed}.npz") as z:
                data = {k: z[k] for k in z.files if k.split("_")[1] not in ("belly", "touch", "initial")}
                current = traces[model] = {a: {k.split("_", 1)[1]: v for k, v in data.items() if k.startswith(a + "_")}
                                           for a in trial.ARMS}
                for arm, track in current.items():
                    data[arm + "_touch"] = z[arm + "_touch"]
                    parent = persistence.PARENTS.get(arm)
                    changed = hold(current[parent], track) if parent else None
                    views = list(search_report.views(group[arm], data, hold_parent=parent))
                    stats = detections(model, seed, track["detection"], track["decision"])
                    sensors.append(dict(condition=c, layout=layout, seed=seed, arm=arm,
                                        simulated=len(track["detection"]), changed=changed,
                                        sightings=sum(v["active"] and v["seen"] and v["sent"] for v in views), **stats))
        for left, right in combinations(persistence.MODELS, 2):
            for arm in trial.ARMS:
                first_read, first_action = prefix(traces[left][arm], traces[right][arm])
                switches.append(dict(facing=facing, layout=layout, seed=seed, arm=arm, left=left, right=right,
                                     first_read=first_read, first_action=first_action))
    write(out / "switches.tsv", switches)
    write(out / "sensors.tsv", sensors)
    print(len(sensors), "histories,", len(switches), "model pairs checked")


def report(out, prior, verify):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, trial.batches, trial.ARMS)
    check(rows, prior)
    if verify:
        leg_report.audit(rows, out)
        audit(groups, out)
    sensors = {(r["condition"], r["layout"], r["seed"], r["arm"]): r for r in guard_report.read(out / "sensors.tsv")}
    sets = {}
    for (condition, layout, seed), group in groups.items():
        for section in (layout,) if layout == "patch" else (layout, "all"):
            sets.setdefault((condition, section), []).append(group)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for row in summary:
        c, h, arm = row["condition"], row["layout"], row["arm"]
        batch = [g[arm] for g in sets[c, h]]
        stats = [sensors[c, r["layout"], r["seed"], arm] for r in batch]
        row.update(triggered=sum(bool(x["trigger_tick"]) for x in batch),
                   touched_before=sum(int(x["touched_before"]) for x in batch),
                   changed=sum(bool(s["changed"]) for s in stats),
                   **{k: sum(int(s[k]) for s in stats) for k in ("sightings", "eligible", "copied", "raw", "usable")})
        if h in ("all", "patch") and arm in ("simple", *trial.SEARCH):
            print(c, h, arm, *(row[k] for k in ("confirmed", "touch", "hit", "clean", "changed")))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp324 scores")
    parser.add_argument("--audit", action="store_true", help="rescore complete motions and verify sensor choices")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
