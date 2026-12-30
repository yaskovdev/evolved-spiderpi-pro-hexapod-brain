"""Exp334. Recover the first live calls separately from the best outcomes seen after lowering."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, early_rest_trial as trial, guard_report, leg_report, region_report, settle_trial
from robot.mat_replay import write
from spider import landing


def select(estimates, endings):
    choices = dict.fromkeys(trial.LEVELS, "choice")
    expected = {"choice"}
    last = -1
    decided = False
    for r in estimates:
        tick = int(r["tick"])
        now, after = float(r["now"]), float(r["after"])
        if decided or tick <= last or not (0. <= now <= 1. and 0. <= after <= 1.):
            raise ValueError("invalid forecast sequence")
        last = tick
        decided = now >= .75 or (now >= .50 and after <= now + .02)
        if int(r["choice"]) != decided:
            raise ValueError("changed Choice")
        if decided or now < min(trial.LEVELS.values()):
            continue
        key = f"at{tick}"
        expected.add(key)
        for arm, threshold in trial.LEVELS.items():
            if now >= threshold and choices[arm] == "choice":
                choices[arm] = key
    if expected != endings.keys():
        raise ValueError("missing or spurious physical branch")
    base = endings["choice"]
    if last > int(base["tick"]) or (decided and (base["stop"] != "rest" or last != int(base["tick"]))):
        raise ValueError("approach continued after Choice")
    for name, r in endings.items():
        if name != "choice" and (name != f"at{r['tick']}" or r["stop"] != "rest"):
            raise ValueError("invalid branch ending")
    return choices


def opportunity(endings, choices):
    old = endings["choice"]
    extra = [r for k, r in endings.items() if k != "choice"]
    clean = any(int(r["clean"]) for r in extra) and not int(old["clean"])
    result = dict(eligible=len(extra), gain=int(clean), avoided=int(clean and int(old["touch"])),
                  hit_gain=int(not int(old["hit"]) and any(int(r["hit"]) for r in extra)))
    for arm, key in choices.items():
        r = endings[key]
        result[arm] = key
        result[arm + "_gain"] = int(clean and int(r["clean"]))
        result[arm + "_loss"] = int(int(old["clean"]) and not int(r["clean"]))
    return result


def timing(endings):
    old = endings["choice"]
    extra = [r for k, r in endings.items() if k != "choice"]
    first = min((float(r["seconds"]) for r in extra), default=None)
    if not int(old["touch"]):
        phase = "clear"
    elif first is None:
        phase = "no_call"
    elif float(old["first_s"]) < first:
        phase = "too_late"
    else:
        phase = "in_time"
    prevented = int(old["touch"]) and any(not int(r["touch"]) for r in extra)
    relabelled = not int(old["clean"]) and any(int(r["clean"]) and r["tick"] == old["tick"] for r in extra)
    return dict(earliest_s=first, phase=phase, preventable=int(prevented), same_tick_gain=int(relabelled))


def collect(patch, pairs, out):
    starts = {(c, layout, first + i): {} for c, layout, first, count in trial.batches() for i in range(count)}
    estimates = defaultdict(list)
    for r in guard_report.read(out / "estimates.tsv"):
        key = region_report.key(r)
        if key not in starts:
            raise ValueError("unknown observation")
        estimates[key].append(r)
    for r in guard_report.read(out / "branches.tsv"):
        endings = starts[region_report.key(r)]
        if r["arm"] in endings:
            raise ValueError("duplicate branch")
        endings[r["arm"]] = r
    controls = defaultdict(dict)
    for folder in (patch, pairs):
        for r in guard_report.read(folder / "returns.tsv"):
            key = region_report.key(r)
            if key in starts and r["arm"] in (*trial.CONTROLS, "residual"):
                if r["arm"] in controls[key]:
                    raise ValueError("duplicate original")
                controls[key][r["arm"]] = r
    return starts, estimates, controls


def audit(starts, estimates, out):
    leg_report.audit([r for endings in starts.values() for r in endings.values()], out)
    for key, endings in starts.items():
        condition, layout, seed = key
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            def trace(name):
                return {k: z[f"{name}_{k}"] for k in ("action", "decision", "q", "initial", "signal", "touch", "belly")}

            ref = trace("choice")
            expected = [int(d[0]) for d in ref["decision"] if d[-2] <= 0.]
            if [int(r["tick"]) for r in estimates[key]] != expected:
                raise ValueError("lost an opportunity to rest")
            for arm, row in endings.items():
                tick = int(row["tick"])
                alt = ref if arm == "choice" else trace(arm)
                if arm != "choice":
                    trial.prefix(ref, alt, tick)
                q = alt["q"][tick]
                disc = alt["initial"] + q[25:27]
                before = settle_trial.rotate(disc - q[:2], -settle_trial.heading(q))
                np.testing.assert_allclose(100 * landing.overlap(before), float(row["before_cm"]))
                np.testing.assert_allclose(100 * np.linalg.norm(alt["q"][-1, 25:27] - q[25:27]),
                                           float(row["lower_shift_cm"]))


def intervals(sets):
    rng = np.random.default_rng(334)
    weights = rng.multinomial(48, np.full(48, 1 / 48), size=10000).astype(float)
    metrics = (*region_report.METRICS, "contact_s")
    for (condition, layout), batch in sets.items():
        seeds = sorted({int(g["choice"]["seed"]) for g in batch})
        if len(seeds) != 48:
            raise ValueError("incomplete draw set")
        for arm in trial.LEVELS:
            delta = np.zeros((len(seeds), len(metrics)))
            for g in batch:
                a, b = g["choice"], g[arm]
                delta[int(a["seed"]) - seeds[0]] += [float(b[k]) - float(a[k]) for k in metrics]
            low, high = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
            for j, k in enumerate(metrics):
                yield dict(condition=condition, layout=layout, arm=arm, metric=k, n=len(batch),
                           net=delta[:, j].sum(), low=low[j], high=high[j])


def report(patch, pairs, out, verify):
    starts, estimates, controls = collect(patch, pairs, out)
    if verify:
        audit(starts, estimates, out)
    sets = defaultdict(list)
    opportunities = []
    for key, endings in starts.items():
        condition, layout, seed = key
        choices = select(estimates[key], endings)
        base = endings["choice"]
        source = controls[key]["region" if layout == "patch" else "residual"]
        if any(base[k] != source[k] for k in base if k not in ("arm", "tick", "before_cm", "lower_shift_cm")):
            raise ValueError(f"changed original outcome on {key}")
        group = {arm: controls[key][arm] for arm in trial.CONTROLS}
        if int(group["still"]["touch"]) or float(group["still"]["loaded"]):
            raise ValueError("nonzero standing control")
        group["choice"] = base
        group.update({arm: endings[k] for arm, k in choices.items()})
        opportunities.append(dict(condition=condition, layout=layout, seed=seed, walk=base["walk"],
                                  **opportunity(endings, choices), **timing(endings)))
        if layout == "patch":
            sets[condition, layout].append(group)
        else:
            floor, echo, visible, disc = condition.split("-")
            sets[floor, "all"].append(group)
            for section in ("all", visible, f"{visible}-{disc}"):
                sets[f"{floor}-{echo}", section].append(group)
    summary, paired = bend_report.summarize(sets, trial.ARMS)
    for name, rows in (("summary", summary), ("pairs", paired), ("opportunities", opportunities),
                       ("intervals", list(intervals(sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(starts), "originals,", sum(len(g) - 1 for g in starts.values()), "additional rests")
    for r in summary:
        if r["layout"] in ("all", "patch") and r["arm"] in ("choice", *trial.LEVELS):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean", "contact_s")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path, help="exp315")
    parser.add_argument("pairs", type=Path, help="exp332")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore full motion histories and match prefixes")
    args = parser.parse_args()
    report(args.patch, args.pairs, args.out, args.audit)
