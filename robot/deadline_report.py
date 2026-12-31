"""Exp381. Compare complete outcomes, including the old lowering and late first choices."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import deadline_trial as trial, decoy_report, frozen_sweep_report, leg_trial

METRICS = (*frozen_sweep_report.METRICS, "timeout", "near", "held", "held_clean")
CLOCKS = (trial.early_trial.SECONDS, trial.SECONDS)


def setting(layout):
    return "original" if layout.endswith("-pinch") else layout.split("-")[1]


def choices(group):
    ref = group["spinhold"]
    if any((a in group) != bool(ref["bend"]) for a in trial.PATHS):
        raise ValueError("missing or extra fixed route")
    for arm in trial.ARMS:
        r = group.get(arm, ref)
        held = float(r["loaded"]) >= .5
        yield arm, dict(r, timeout=int(r["stop"] == "timeout"), near=int(r["stop"] == "near"),
                        held=int(held), held_clean=int(held and not int(r["touch"])))


def changed(before, after):
    if before["stop"] not in ("timeout", "still"):
        if any(before[k] != after[k] for k in ("stop", "seconds", "first_s", "bend", "goal", *METRICS)):
            raise ValueError("non-timeout changed at the longer limit")
    if before["bend"] and (before["bend"], before["goal"]) != (after["bend"], after["goal"]):
        raise ValueError("different route before the clock ran out")
    if int(before["touch"]) and not int(before["first_lower"]) and before["first_s"] != after["first_s"]:
        raise ValueError("contact in the unchanged walk moved")
    clear = before["timeout"] and not int(before["touch"])
    return dict(clear_timeout=int(clear), late_contact=int(clear and int(after["touch"])),
                late_clean=int(before["timeout"] and int(after["clean"])))


def batches(prior, current):
    if prior.keys() != current.keys():
        raise ValueError("unpaired settings")
    sets, cases = defaultdict(list), []
    for key, g in current.items():
        condition, layout, seed = key
        family = setting(layout)
        old, new = dict(choices(prior[key])), dict(choices(g))
        batch = {"region": old["region"]}
        late = not old["spinhold"]["bend"] and bool(new["spinhold"]["bend"])
        for arm in trial.ARMS:
            x, y = old[arm], new[arm]
            for clock, r in zip(CLOCKS, (x, y), strict=True):
                batch[f"{clock}-{arm}"] = r
            lost = int(old["spinhold"]["hit"]) and x["timeout"]
            cases.append(dict(condition=condition, family=family, layout=layout, seed=seed, arm=arm,
                              old_arm=x["arm"], new_arm=y["arm"], late_choice=int(late),
                              old_stop=x["stop"], new_stop=y["stop"], old_s=x["seconds"], new_s=y["seconds"],
                              old_touch=x["touch"], new_touch=y["touch"], old_hit=x["hit"], new_hit=y["hit"],
                              old_clean=x["clean"], new_clean=y["clean"], old_load=x["any_load"], new_load=y["any_load"],
                              lost_to_timeout=lost, recovered=int(lost and int(y["clean"])), **changed(x, y)))
        sets[condition, family].append(batch)
    return sets, cases


def totals(sets, cases):
    details = defaultdict(lambda: defaultdict(int))
    for r in cases:
        counts = details[r["condition"], r["family"], r["arm"]]
        for k in ("late_choice", "lost_to_timeout", "recovered", "clear_timeout", "late_contact", "late_clean"):
            counts[k] += r[k]
        counts["late_choice_clean"] += r["late_choice"] * int(r["new_clean"])
    for (condition, family), batch in sets.items():
        for arm in trial.ARMS:
            counts = details[condition, family, arm]
            for g in batch:
                decoy_report.transitions(counts, g[f"{CLOCKS[0]}-{arm}"], g[f"{CLOCKS[1]}-{arm}"])
            yield dict(condition=condition, family=family, arm=arm, n=len(batch), **counts)


def contrasts():
    a, b = CLOCKS
    return ([(f"{b}-{arm}", f"{a}-{arm}") for arm in trial.ARMS]
            + [(f"{s}-{arm}", f"{s}-spinhold") for s in CLOCKS for arm in trial.PATHS])


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    prior, current = trial.prior_groups(directory, pilot), trial.index(out, pilot)
    frozen_sweep_report.join(out, current, extras=())
    sets, cases = batches(prior, current)
    summary, switches = [], []
    for (condition, family), batch in sets.items():
        for clock in CLOCKS:
            for arm in trial.ARMS:
                name = f"{clock}-{arm}"
                scores = {k: sum(float(g[name][k]) for g in batch) for k in METRICS}
                info = dict(condition=condition, family=family, seconds=clock, arm=arm, n=len(batch))
                summary.append(dict(**info, **scores))
                if arm in trial.PATHS:
                    counts = defaultdict(int)
                    for g in batch:
                        decoy_report.transitions(counts, g[f"{clock}-spinhold"], g[name])
                    switches.append(dict(**info, **counts))
                if arm in ("spinhold", *trial.PATHS):
                    print(condition, family, clock, arm, *(int(scores[k]) for k in (*METRICS[:5], "timeout")))
    write(out / "summary.tsv", summary)
    write(out / "cases.tsv", cases)
    write(out / "clock.tsv", list(totals(sets, cases)))
    write(out / "routes.tsv", switches)
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=381, contrasts=contrasts(),
                                                                 metrics=METRICS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
