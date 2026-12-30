"""Exp332. Compare the two placements of the second post with all repeats of a draw kept together."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import bend_report, cause_report, echo_clock, guard_report, leg_report, menu_report, menu_trial, region_report
from robot import post_pair_trial as trial
from robot import residual_report, return_scan, route_menu, wall_report
from robot.mat_replay import write

METRICS = (*region_report.METRICS, "contact_s")
BASES = ("spread", "regret", "core")


def batches(groups):
    sets = {}
    for (condition, layout, seed), group in groups.items():
        floor, echo, visible, disc = condition.split("-")
        ref = groups["drag-ordinary-both-plain", "along", seed]["simple"]
        for arm, row in group.items():
            if any(row[k] != ref[k] for k in ("walk", "heading", "distance", "offset")):
                raise ValueError("changed the start or the first post")
            if float(row["second"]) != float(ref["second"]) * (1 if layout == "along" else -1):
                raise ValueError("unmatched reflected post")
            if (row["floor"], row["echo"], row["visible"], int(row["ghost"]), int(row["hidden"])) != (
                    floor, echo, visible, int(disc == "ghost"), int(visible == "neither")):
                raise ValueError("inconsistent sensor label")
            if row["stop"] not in leg_report.STOPS or (arm == "still" and (int(row["touch"]) or float(row["loaded"]))):
                raise ValueError("invalid stop or standing outcome")
            if arm in ("core", "residual"):
                other = group[row["selected"]]
                if any(row[k] != other[k] for k in row if k not in ("arm", "selected")):
                    raise ValueError("not the chosen walk")
        for key in ("all", layout, disc, visible, f"{visible}-{disc}", f"{visible}-{disc}-{layout}"):
            sets.setdefault((f"{floor}-{echo}", key), []).append(group)
    return sets


def trades(batch, arm):
    changes = [(g["spread"], g[arm]) for g in batch if g["spread"]["bend"] != g[arm]["bend"]]
    return dict(changed=len(changes),
                saved=sum(bool(a["obstacle"]) and not b["obstacle"] for a, b in changes),
                new=sum(not a["obstacle"] and bool(b["obstacle"]) for a, b in changes),
                first_to_second=sum(a["obstacle"] == "leg0" and b["obstacle"] == "leg1" for a, b in changes),
                second_to_first=sum(a["obstacle"] == "leg1" and b["obstacle"] == "leg0" for a, b in changes),
                new_second=sum(not a["obstacle"] and b["obstacle"] == "leg1" for a, b in changes))


def by_seed(batch, base):
    totals = np.zeros((trial.COUNT, len(METRICS)))
    for group in batch:
        a, b = group[base], group["residual"]
        totals[int(a["seed"]) - trial.FIRST] += [float(b[k]) - float(a[k]) for k in METRICS]
    return totals


def intervals(sets):
    rng = np.random.default_rng(332)
    weights = rng.multinomial(trial.COUNT, np.full(trial.COUNT, 1. / trial.COUNT), 10000).astype(float)
    for (condition, layout), batch in sets.items():
        for base in BASES:
            totals = by_seed(batch, base)
            low, high = np.percentile(weights @ totals, [2.5, 97.5], axis=0)
            for j, metric in enumerate(METRICS):
                yield dict(condition=condition, layout=layout, base=base, arm="residual", metric=metric,
                           n=len(batch), draws=len(totals), net=totals[:, j].sum(), low=low[j], high=high[j])


def history(trace):
    reports, views = bend_report.history(trace["action"], trace["signal"], trace["decision"])
    return reports.copy(), views.copy(), trace["action"][:int(views[-1, 0]), :3].copy()


def save(path, histories):
    # Keep the whole prefix for the alias test, including the approach before confirmation.
    fields = {}
    for name, records in zip(("reports", "views", "commands"), zip(*histories.values()), strict=True):
        fields[name] = np.concatenate(records)
        fields[name + "_end"] = np.cumsum([len(r) for r in records])
    np.savez_compressed(path, keys=list(histories), **fields)


def load(path):
    with np.load(path) as z:
        keys = [(c, layout, int(seed)) for c, layout, seed in z["keys"]]
        columns = [np.split(z[name], z[name + "_end"][:-1]) for name in ("reports", "views", "commands")]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate departure")
        return dict(zip(keys, zip(*columns, strict=True), strict=True))


def choices(groups, histories):
    if histories.keys() != {key for key, group in groups.items() if group["simple"]["bend"]}:
        raise ValueError("missing or spurious departure")
    for key, group in groups.items():
        condition, layout, seed = key
        ref = group["simple"]
        scan = costs = None
        if ref["bend"]:
            reports, views, _ = histories[key]
            scan, bend = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                             views[-1, 11:13], route_menu.Scan("residual", None))
            if scan.goal != int(ref["goal"]) or bend != float(group["residual"]["bend"]):
                raise ValueError("unreproduced Residual")
            costs = scan.table
        if menu_trial.eligible(group):
            if costs is None:
                raise ValueError("missing cost table")
            regret = min(range(costs.shape[1]), key=lambda i: max(r[i] - min(r) for r in costs))
            if float(group["regret"]["bend"]) != menu_report.OFFSETS[regret]:
                raise ValueError("unreproduced Regret")
        elif any(group[a]["bend"] != ref["bend"] for a in trial.ARMS[5:]):
            raise ValueError("changed route without a menu")
        source = residual_report.decide(group, scan, costs)
        for arm in ("core", "residual"):
            if group[arm]["selected"] != source[arm]:
                raise ValueError(f"unreproduced {arm}")
        yield dict(condition=condition, layout=layout, seed=seed, walk=ref["walk"], goal=ref["goal"],
                   spread=group["spread"]["bend"], regret=group["regret"]["bend"],
                   core=source["core"], residual=source["residual"],
                   delta_core=scan.delta[1] if costs is not None else None,
                   delta_residual=scan.delta[2] if costs is not None else None)


def same_inputs(a, b):
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=True))


def aliases(groups, histories):
    for floor, disc, seed in product(trial.FACTORS[0], trial.FACTORS[3], range(trial.FIRST, trial.FIRST + trial.COUNT)):
        condition = f"{floor}-silent-first-{disc}"
        keys = [(condition, layout, seed) for layout in trial.LAYOUTS]
        paired = all(k in histories for k in keys)
        same = paired and same_inputs(*(histories[k] for k in keys))
        for arm in trial.ARMS[3:]:
            a, b = (groups[k][arm] for k in keys)
            if same and (a["goal"], a["bend"]) != (b["goal"], b["bend"]):
                raise ValueError("different choice on identical inputs")
            yield dict(condition=condition, seed=seed, walk=a["walk"], arm=arm, paired=int(paired), same=int(same),
                       along=a["bend"], across=b["bend"], along_post=a["obstacle"], across_post=b["obstacle"],
                       **{f"{side}_{k}": r[k] for side, r in zip(trial.LAYOUTS, (a, b), strict=True)
                          for k in region_report.METRICS})


def before_contact(a, b):
    first = min((hit[0] for t in (a, b) if len(hit := np.flatnonzero(t["touch"]))), default=None)
    if first is None:
        return dict(first_s=None, same_reports=None, same_motion=None)
    # The control tick begins with measurements. Contact can happen on its first physics step.
    tick = first // region_report.STEPS

    def reports(t):
        views = t["decision"]
        return t["signal"][:tick // echo_clock.EVERY + 1, :4], views[views[:, 0] <= tick, :13]

    def motion(t):
        return t["action"][:tick + 1], t["q"][:tick + 1]

    return dict(first_s=first / 500, same_reports=int(same_inputs(reports(a), reports(b))),
                same_motion=int(same_inputs(motion(a), motion(b))))


def precontact(out, pairs):
    for pair in pairs:
        if not pair["same"] or pair["along_clean"] == pair["across_clean"]:
            continue
        traces = []
        for layout in trial.LAYOUTS:
            with np.load(out / f"{pair['condition']}-{layout}-{pair['seed']}.npz") as z:
                traces.append({k: z[f"{pair['arm']}_{k}"] for k in ("action", "signal", "decision", "q", "touch")})
        yield dict(**pair, **before_contact(*traces))


def switches(scans, layout, seed):
    for factors, traces in scans.items():
        floor, echo, visible, disc = factors
        targets = []
        if echo == "ordinary":
            targets.append((floor, "silent", visible, disc))
        if disc == "plain":
            targets.append((floor, echo, visible, "ghost"))
        mask = trial.MISSED[visible]
        for other, alt in trial.MISSED.items():
            if sum(alt) == sum(mask) + 1:
                targets.append((floor, echo, other, disc))
        for target in targets:
            for arm in trial.ARMS:
                diff = wall_report.prefix(traces[arm], scans[target][arm], target[1] != echo)
                yield dict(condition="-".join(factors), layout=layout, seed=seed,
                           other="-".join(target), arm=arm, **diff)


def audit(groups, out):
    histories = {}
    comparisons = []
    for layout, seed, floor in product(trial.LAYOUTS, range(trial.FIRST, trial.FIRST + trial.COUNT), trial.FACTORS[0]):
        scans = {}
        for rest in product(*trial.FACTORS[1:]):
            factors = (floor, *rest)
            condition = "-".join(factors)
            key = condition, layout, seed
            with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
                scans[factors] = traces = {arm: {k: z[f"{arm}_{k}"] for k in ("action", "signal", "decision", "q")}
                                           for arm in trial.ARMS}
            if groups[key]["simple"]["bend"]:
                histories[key] = history(traces["simple"])
                for arm in ("region", *trial.ARMS[5:]):
                    if not same_inputs(histories[key], history(traces[arm])):
                        raise ValueError(f"different departure histories for {arm} on {key}")
        comparisons.extend(switches(scans, layout, seed))
    save(out / "departures.npz", histories)
    write(out / "switches.tsv", comparisons)
    print(len(comparisons), "sensor switches,", len(histories), "common departures", flush=True)


def report(out, verify):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, trial.batches, trial.ARMS)
    sets = batches(groups)
    if verify:
        leg_report.audit(rows, out)
        print(len(rows), "rescored histories", flush=True)
        audit(groups, out)
    histories = load(out / "departures.npz")
    selected = list(choices(groups, histories))
    print(sum(r["delta_core"] is not None for r in selected), "menus reproduced")
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        batch = sets[r["condition"], r["layout"]]
        arm = r["arm"]
        r.update(first=sum(g[arm]["obstacle"] == "leg0" for g in batch),
                 second=sum(g[arm]["obstacle"] == "leg1" for g in batch))
        if arm in (*BASES, "residual") and r["layout"] == "first-ghost" and r["condition"].endswith("silent"):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean", "contact_s", "first", "second")))
    shifts = [dict(condition=c, layout=k, arm=arm, **trades(batch, arm))
              for (c, k), batch in sets.items() for arm in ("regret", "core", "residual")]
    matched = list(aliases(groups, histories))
    if verify:
        write(out / "precontact.tsv", list(precontact(out, matched)))
    for name, data in (("choices", selected), ("aliases", matched), ("summary", summary),
                       ("pairs", pairs), ("trades", shifts), ("intervals", list(intervals(sets)))):
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore all walks and check each sensor switch")
    args = parser.parse_args()
    report(args.out, args.audit)
