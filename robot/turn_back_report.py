"""Exp337. Distinguish a new shared motion from one a fixed rule can actually select."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, common_route_report as old, echo_clock, guard_report, leg_report
from robot import post_pair_report as paired, post_pair_trial, region_report, return_scan, turn_back_trial as trial
from robot.mat_replay import write
from spider import sonar_route

NEW = tuple(f"{rule}{i}" for rule in trial.RULES for i in trial.INDEX)
OPTIONS = (*old.PATHS, *NEW)
ARMS = ("still", "stock", "slow", "region", "spread", "residual", *trial.RULES)


def handoff(trace, first, goal=0, *, first_remaining=.75):
    """Independently find the first waypoint crossing in reported odometry, not MuJoCo coordinates."""
    reports, views, _ = paired.history(trace)
    target = views[-1, 11:13]
    centre = reports[-1, 2] + np.arctan2(target[1], target[0])
    shift = complex(*return_scan.GOALS[goal - 1]) if goal else 0j
    aim = np.linalg.norm(target) + shift
    axis = centre + np.angle(aim)
    times = trace["decision"]
    active = times[(times[:, 0] >= views[-1, 0]) & (times[:, -2] <= 0.) & np.isfinite(times[:, 11])]
    ticks = active[:, 0].astype(int)
    rotation = trace["signal"][ticks // echo_clock.EVERY, 2] - axis
    remaining = (active[:, 11] + 1j * active[:, 12]) * np.exp(1j * rotation)
    remaining += shift * np.exp(1j * (centre - axis))
    waypoint = first_remaining * abs(aim) - 1j * first
    reached = ticks[np.abs(remaining - waypoint) <= .05]
    return int(reached[0]) if len(reached) else None


def verify_paths(prior, fixed, out, key, group, history):
    c, layout, seed = key
    name = f"{c}-{layout}-{seed}.npz"

    def trace(z, arm):
        return {k: z[f"{arm}_{k}"] for k in ("signal", "decision", "q", "action", "touch", "belly")}

    with np.load(prior / name) as a, np.load(fixed / name) as b, np.load(out / name) as new:
        for i in trial.INDEX:
            path = f"path{i}"
            source = group[path]["arm"]
            base = trace(b if source == path else a, source)
            if not paired.same_inputs(history, paired.history(base)):
                raise ValueError("unmatched initial detour")
            tick = handoff(base, sonar_route.OFFSETS[i])
            for rule in trial.RULES:
                arm = f"{rule}{i}"
                row = group[arm]
                if row["handoff"] != ("" if tick is None else str(tick)):
                    raise ValueError(f"changed first waypoint on {key} {arm}")
                trial.match(base, trace(new, arm), tick)


def extend(group, paths, rows):
    ref = group["residual"]
    if int(group["still"]["touch"]) or float(group["still"]["loaded"]):
        raise ValueError("nonzero standing control")
    group.update(paths)
    if not ref["bend"]:
        if rows:
            raise ValueError("branch without departure")
        group.update(dict.fromkeys((*NEW, *trial.RULES), ref))
        return
    if int(ref["goal"]) != 0:
        raise ValueError("handoff check requires a centre aim")
    if len(rows) != len(NEW) or {r["arm"] for r in rows} != set(NEW):
        raise ValueError("missing or duplicate continuation")
    for r in rows:
        rule, bend = r["rule"], float(r["bend"])
        if (r["arm"] != f"{rule}{sonar_route.OFFSETS.index(bend)}" or
                float(r["exit_cm"]) != 100 * bend * trial.RULES[rule]):
            raise ValueError("wrong continuation")
        if any(r[k] != ref[k] for k in ("walk", "goal", "used", "scan_s", "gap", "intrusion_cm", "offset",
                                        "hidden", "ghost")):
            raise ValueError("changed the first look")
        group[r["arm"]] = r
    index = sonar_route.OFFSETS.index(float(ref["bend"]))
    for rule in trial.RULES:
        group[rule] = group[f"{rule}{index}"] if index else ref


def compare(groups, histories, keys, original):
    prior = old.compare(groups, histories, keys)
    if any(str(v) != original[k] for k, v in prior.items()):
        raise ValueError("changed the original opportunity set")
    menus = [groups[k] for k in keys]
    category, clean, shared, safe = old.common(menus, OPTIONS)
    if not prior["same"]:
        category, shared, safe = "unmatched", set(), set()
    first = menus[0]["residual"]["bend"]
    retained = [k for k in shared if menus[0][k]["bend"] == first]

    def names(arms):
        return ",".join(k for k in OPTIONS if k in arms)

    return dict(same=prior["same"], split=prior["split"], previous=prior["category"], first=first,
                category=category, shared=names(shared), retained=names(retained), safe=names(safe),
                sets="|".join(map(names, clean)))


def comparisons(groups, histories, fixed):
    previous = {(r["floor"], int(r["seed"])): r for r in guard_report.read(fixed / "common.tsv")
                if (r["visible"], r["disc"]) == ("first", "ghost")}
    floors = post_pair_trial.FACTORS[0]
    for floor in (*floors, "joint"):
        for seed in range(post_pair_trial.FIRST, post_pair_trial.FIRST + post_pair_trial.COUNT):
            keys = [(f"{f}-silent-first-ghost", layout, seed) for f in (floors if floor == "joint" else (floor,))
                    for layout in post_pair_trial.LAYOUTS]
            yield dict(floor=floor, seed=seed, **compare(groups, histories, keys, previous.pop((floor, seed))))
    if previous:
        raise ValueError("unexpected original case")


def intervals(sets):
    n = post_pair_trial.COUNT
    rng = np.random.default_rng(337)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    metrics = (*region_report.METRICS, "contact_s")
    for (floor, layout), batch in sets.items():
        for rule in trial.RULES:
            values = np.zeros((n, len(metrics)))
            for group in batch:
                a, b = group["residual"], group[rule]
                values[int(a["seed"]) - post_pair_trial.FIRST] += [float(b[k]) - float(a[k]) for k in metrics]
            low, high = np.percentile(weights @ values, [2.5, 97.5], axis=0)
            for j, metric in enumerate(metrics):
                yield dict(floor=floor, layout=layout, arm=rule, metric=metric, n=len(batch), draws=n,
                           net=values[:, j].sum(), low=low[j], high=high[j])


def timing(key, group):
    c, layout, seed = key
    ref = group["residual"]
    tick = group["taper"].get("handoff")
    if not int(ref["touch"]):
        phase = "clear"
    elif not tick:
        phase = "no_branch"
    else:
        phase = "before" if float(ref["first_s"]) < int(tick) / echo_clock.HZ else "after"
    safe = any(not int(group[r]["touch"]) for r in trial.RULES)
    clean = any(int(group[r]["clean"]) for r in trial.RULES)
    if safe and phase in ("before", "no_branch"):
        raise ValueError("prevented a contact before the path could change")
    return dict(condition=c, layout=layout, seed=seed, bend=ref["bend"], handoff=tick, first_s=ref["first_s"],
                phase=phase, preventable=int(phase == "after" and safe), rescued=int(int(ref["touch"]) and clean))


def report(prior, fixed, out, audit):
    extra = guard_report.read(out / "paths.tsv")
    if audit:
        leg_report.audit(extra, out)
    histories = paired.load(prior / "departures.npz")
    groups, additions, sets = {}, defaultdict(list), defaultdict(list)
    for r in extra:
        additions[region_report.key(r)].append(r)
    for key, group, paths in trial.menus(prior, fixed):
        extend(group, paths, additions.pop(key, []))
        if (key in histories) != bool(group["residual"]["bend"]):
            raise ValueError("changed set of departures")
        if audit and key in histories:
            verify_paths(prior, fixed, out, key, group, histories[key])
        groups[key] = group
        for section in ("all", key[1]):
            sets[key[0].split("-")[0], section].append(group)
    if additions:
        raise ValueError("unmatched continuations")
    comparison = list(comparisons(groups, histories, fixed))
    summary, pairs = bend_report.summarize(sets, (*ARMS, *OPTIONS))
    for name, rows in (("common", comparison), ("summary", summary), ("pairs", pairs),
                       ("intervals", list(intervals(sets))), ("timing", [timing(k, g) for k, g in groups.items()])):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(extra), "added paths")
    for floor in (*post_pair_trial.FACTORS[0], "joint"):
        split = [r for r in comparison if r["floor"] == floor and r["split"]]
        print(floor, "shared", sum(bool(r["shared"]) for r in split), "of", len(split),
              "retained", sum(bool(r["retained"]) for r in split),
              "formerly missing", sum(bool(r["shared"]) and r["previous"] == "some_missing" for r in split))
    for r in summary:
        if r["layout"] == "all" and r["arm"] in ARMS:
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean")), round(r["contact_s"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore new motions and find each branch point")
    args = parser.parse_args()
    report(args.prior, args.fixed, args.out, args.audit)
