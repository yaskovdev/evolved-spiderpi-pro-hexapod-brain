"""Exp335. A shared choice must work before the robot can distinguish the two placements."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, common_route_trial as trial, guard_report, leg_report, menu_trial
from robot import post_pair_report as paired, post_pair_trial, region_report
from robot.mat_replay import write
from spider import sonar_route

PATHS = tuple(f"path{i}" for i in range(len(sonar_route.OFFSETS)))
ARMS = ("still", "stock", "slow", "region", "spread", "residual", *PATHS)


def expand(group, extra):
    ref = group["simple"]
    paths = trial.known(group)
    if not paths:
        if extra:
            raise ValueError("choice without a departure")
        return dict.fromkeys(PATHS, ref)
    for r in extra:
        index = sonar_route.OFFSETS.index(float(r["bend"]))
        if index in paths or r["arm"] != PATHS[index]:
            raise ValueError("duplicate or mislabelled choice")
        for k in ("walk", "goal", "used", "scan_s", "gap", "intrusion_cm", "heading", "distance", "offset",
                  "second", "floor", "echo", "visible", "ghost", "hidden"):
            if r[k] != ref[k]:
                raise ValueError(f"changed {k} before departure")
        paths[index] = r
    if set(paths) != set(range(len(PATHS))):
        raise ValueError("incomplete menu")
    return {arm: paths[i] for i, arm in enumerate(PATHS)}


def verify_paths(prior, out, key, paths, history):
    c, layout, seed = key
    name = f"{c}-{layout}-{seed}.npz"

    def trace(z, arm):
        return {k: z[f"{arm}_{k}"] for k in ("signal", "decision", "action", "q")}

    with np.load(prior / name) as original, np.load(out / name) as new:
        ref = trace(original, "simple")
        for name, row in paths.items():
            arm = row["arm"]
            alt = trace(new if arm == name else original, arm)
            menu_trial.match(ref, alt)
            if not paired.same_inputs(history, paired.history(alt)):
                raise ValueError("different observations for the same departure")


def common(menus, paths=PATHS):
    clean = [{k for k in paths if int(g[k]["clean"])} for g in menus]
    clear = [{k for k in paths if not int(g[k]["touch"])} for g in menus]
    shared = set.intersection(*clean)
    category = ("shared" if shared else "disjoint" if all(clean) else
                "some_missing" if any(clean) else "none")
    return category, clean, shared, set.intersection(*clear)


def indices(paths):
    return ",".join(str(i) for i, arm in enumerate(PATHS) if arm in paths)


def compare(groups, histories, keys):
    menus = [groups[k] for k in keys]
    present = all(k in histories for k in keys)
    same = present and all(paired.same_inputs(histories[keys[0]], histories[k]) for k in keys[1:])
    results = [int(g["residual"]["clean"]) for g in menus]
    if same and len({g["residual"]["bend"] for g in menus}) != 1:
        raise ValueError("different actions on identical evidence")
    splits = sum(a != b for a, b in zip(results[::2], results[1::2], strict=True))
    category, clean, shared, clear = common(menus)
    return dict(walk=menus[0]["simple"]["walk"], present=int(present), same=int(same),
                residual="".join(map(str, results)), split=int(same and splits * 2 == len(keys)),
                missed=int(same and not all(results)), sets="|".join(map(indices, clean)),
                category=category if same else "unmatched", shared=indices(shared) if same else "",
                clear=indices(clear) if same else "")


def pairs(groups, histories):
    floors, _, _, discs = post_pair_trial.FACTORS
    for visible in ("first", "neither"):
        for disc in discs:
            for seed in range(post_pair_trial.FIRST, post_pair_trial.FIRST + post_pair_trial.COUNT):
                for floor in (*floors, "joint"):
                    keys = [(f"{f}-silent-{visible}-{disc}", layout, seed)
                            for f in (floors if floor == "joint" else [floor]) for layout in post_pair_trial.LAYOUTS]
                    yield dict(floor=floor, visible=visible, disc=disc, seed=seed, **compare(groups, histories, keys))


def report(prior, out, audit):
    groups = trial.controls(prior)
    histories = paired.load(prior / "departures.npz")
    extra = guard_report.read(out / "paths.tsv")
    if audit:
        leg_report.audit([r for g in groups.values() for r in g.values()], prior)
        leg_report.audit(extra, out)
    additions, batches = defaultdict(list), defaultdict(list)
    for row in extra:
        additions[region_report.key(row)].append(row)
    for key, group in groups.items():
        condition, layout, _ = key
        if int(group["still"]["touch"]) or float(group["still"]["loaded"]):
            raise ValueError("nonzero standing outcome")
        paths = expand(group, additions.pop(key, []))
        if (key in histories) != bool(group["simple"]["bend"]):
            raise ValueError("departure mismatch")
        if audit and key in histories:
            verify_paths(prior, out, key, paths, histories[key])
        group.update(paths)
        for section in ("all", layout):
            batches[condition, section].append(group)
    if additions:
        raise ValueError("unknown start")
    matched = list(pairs(groups, histories))
    summary, deltas = bend_report.summarize(batches, ARMS)
    for name, rows in (("summary", summary), ("pairs", deltas), ("common", matched)):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(extra), "added detours")
    for floor in (*post_pair_trial.FACTORS[0], "joint"):
        for visible in ("first", "neither"):
            for disc in post_pair_trial.FACTORS[3]:
                batch = [r for r in matched if (r["floor"], r["visible"], r["disc"]) == (floor, visible, disc)]
                print(floor, visible, disc, "equal", sum(r["same"] for r in batch),
                      *(f"{k} shared {sum(bool(r['shared']) for r in batch if r[k])}/{sum(r[k] for r in batch)}"
                        for k in ("split", "missed")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="match departures and rescore old and new histories")
    args = parser.parse_args()
    report(args.prior, args.out, args.audit)
