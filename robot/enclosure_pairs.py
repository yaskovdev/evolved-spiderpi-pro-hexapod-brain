"""Exp358. Compare changes on the same draws, including where one room has no second sweep."""
from collections import defaultdict

import numpy as np

from robot import enclosure_trial as trial, frozen_sweep_report as prior

EDGES = (("near-echo", "near-mute"), ("large-echo", "large-mute"),
         ("near-echo", "large-echo"), ("near-mute", "large-mute"))
CONTRASTS = (("spinhold", "stock"), ("spinhold", "slow"), ("spinhold", "region"), ("joint", "region"),
             ("finish", "spinhold"), ("finish", "joint"), ("finish", "look"), ("finish", "lookplan"))
METRICS = (*prior.METRICS, "post", "wall")


def motion(a, b, old, new, fixed_size):
    from robot import echo_clock, region_report, weak_audit

    sector = None
    if fixed_size:
        # Only the sonar may differ on the common path, even at the decision that changes it.
        event = weak_audit.compare(a, b, old, new)
        first, command = event["first_read"], event["first_action"]
    else:
        x, y = a["action"], b["action"]
        n = min(len(x), len(y))
        changed = np.flatnonzero((x[:n, :3] != y[:n, :3]).any(axis=1))
        command = int(changed[0]) if len(changed) else n if len(x) != len(y) or old["stop"] != new["stop"] else None
        end = n if command is None else command
        count = min(end // echo_clock.EVERY + 1, len(a["signal"]), len(b["signal"]))
        changed = np.flatnonzero(a["signal"][:count, 3] != b["signal"][:count, 3])
        first = int(changed[0]) * echo_clock.EVERY if len(changed) else None
        views = [t["decision"][t["decision"][:, 0] <= end] for t in (a, b)]
        count = min(map(len, views))
        va, vb = (v[:count] for v in views)
        changed = np.flatnonzero((va[:, 4:11] != vb[:, 4:11]).any(axis=1))
        sector = int(va[changed[0], 0]) if len(changed) else None
    touch = [int(h[0]) for trace in (a, b) if len(h := np.flatnonzero(trace["touch"]))]
    early = command is not None and (not touch or command * region_report.STEPS <= min(touch))
    if early:
        np.testing.assert_array_equal(a["q"][:command + 1], b["q"][:command + 1])
        if not fixed_size:
            np.testing.assert_array_equal(va[:, :4], vb[:, :4])
            if first is None and sector is None:
                raise ValueError("command changed before a changed range or contact")
    return dict(first_echo=first, first_sector=sector, first_action=command,
                changed=int(command is not None), before_contact=int(early))


def switches(mode, seed, groups, tracks):
    for base, cell in EDGES:
        fixed = base.split("-")[0] == cell.split("-")[0]
        for arm in prior.ARMS:
            a, b = (groups[c].get(arm, groups[c]["spinhold"]) for c in (base, cell))
            x, y = tracks[base][a["arm"]], tracks[cell][b["arm"]]
            event = motion(x, y, a, b, fixed)
            if fixed and event["first_echo"] is None and any(a[k] != b[k] for k in prior.METRICS[:3]):
                raise ValueError("different outcomes on identical sonar inputs")
            yield dict(condition=mode, seed=seed, base=base, cell=cell, arm=arm, **event,
                       **{k: int(b[k]) - int(a[k]) for k in prior.METRICS[:3]})


def cells(groups):
    sets = defaultdict(list)
    for (condition, layout, seed), g in groups.items():
        cell = layout.split("-", 2)[2]
        mode = condition.split("-")[-1]
        if layout != trial.layout(seed, cell):
            raise ValueError("different passage shape")
        for r in g.values():
            r["post"] = int(r["obstacle"].startswith("leg"))
            r["wall"] = int(r["obstacle"][:1] in ("x", "y"))
            if r["post"] + r["wall"] != int(r["touch"]):
                raise ValueError("unknown obstacle")
        sets[mode, cell].append(g)
        if mode in ("both", "mixed"):
            sets["both+mixed", cell].append(g)
    return sets


def effects(sets):
    """Difference within each room pair first. Resample an entire draw, never individual settings."""
    changes = defaultdict(list)
    for mode in (*trial.omit_trial.MODES, "both+mixed"):
        for base, cell in EDGES:
            for a, b in zip(sets[mode, base], sets[mode, cell], strict=True):
                for k in ("condition", "seed", "heading", "distance", "offset", "masked", "ghost"):
                    if a["region"][k] != b["region"][k]:
                        raise ValueError(f"unpaired {k}")
                delta = {arm: {k: float(b[arm][k]) - float(a[arm][k]) for k in METRICS} for arm in prior.ARMS}
                delta["region"]["seed"] = a["region"]["seed"]
                changes[mode, f"{cell}_vs_{base}"].append(delta)
    return changes


def summarize(out, groups):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets = cells(groups)
    summary, pairs = bend_report.summarize(sets, prior.ARMS)
    for row in summary:
        batch = sets[row["condition"], row["layout"]]
        for k in ("any_load", "any_clean", "post", "wall"):
            row[k] = sum(g[row["arm"]][k] for g in batch)
    coverage = [dict(condition=mode, layout=cell, n=len(batch), **prior.coverage(batch))
                for (mode, cell), batch in sets.items()]
    intervals = width_pair_report.intervals({**sets, **effects(sets)}, seed=358, contrasts=CONTRASTS, metrics=METRICS)
    for name, rows in (("summary", summary), ("coverage", coverage), ("pairs", pairs), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["condition"] == "both+mixed":
            print(r["layout"], r["arm"], *(r[k] for k in ("touch", "hit", "clean", "any_load", "post", "wall")))
