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

    touch = min((int(h[0]) for trace in (a, b) if len(h := np.flatnonzero(trace["touch"]))), default=None)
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
        # A collision can move the body under an unchanged command. Compare reports only up to that step.
        if touch is not None:
            end = min(end, touch // region_report.STEPS)
        np.testing.assert_array_equal(a["q"][:end + 1], b["q"][:end + 1])
        count = min(end // echo_clock.EVERY + 1, len(a["signal"]), len(b["signal"]))
        np.testing.assert_array_equal(a["signal"][:count, :3], b["signal"][:count, :3])
        changed = np.flatnonzero(a["signal"][:count, 3] != b["signal"][:count, 3])
        first = int(changed[0]) * echo_clock.EVERY if len(changed) else None
        views = [t["decision"][t["decision"][:, 0] <= end] for t in (a, b)]
        count = min(map(len, views))
        va, vb = (v[:count] for v in views)
        np.testing.assert_array_equal(va[:, :4], vb[:, :4])
        changed = np.flatnonzero((va[:, 4:11] != vb[:, 4:11]).any(axis=1))
        sector = int(va[changed[0], 0]) if len(changed) else None
    early = command is not None and (touch is None or command * region_report.STEPS <= touch)
    if early and first is None and sector is None:
        raise ValueError("command changed before a changed range or contact")
    return dict(first_echo=first, first_sector=sector, first_action=command, first_touch_sample=touch,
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


def checked_events(out, groups):
    from robot import guard_report, region_report

    seen = set()
    for row in guard_report.read(out / "switches.tsv"):
        mode, arm, seed = row["condition"], row["arm"], int(row["seed"])
        edge = row["base"], row["cell"]
        key = mode, seed, edge, arm
        if key in seen or edge not in EDGES or arm not in prior.ARMS:
            raise ValueError(f"unexpected motion pair: {key}")
        seen.add(key)
        a, b = (groups[f"view-mid-{mode}", trial.layout(seed, cell), seed][arm] for cell in edge)
        if any(int(row[k]) != int(b[k]) - int(a[k]) for k in prior.METRICS[:3]):
            raise ValueError(f"wrong paired outcomes: {key}")
        touch = min((round(float(r["first_s"]) * 500) for r in (a, b) if r["first_s"]), default=None)
        tick = int(row["first_action"]) if row["first_action"] else None
        early = tick is not None and (touch is None or tick * region_report.STEPS <= touch)
        if (row["first_touch_sample"] != ("" if touch is None else str(touch))
                or int(row["changed"]) != (tick is not None) or int(row["before_contact"]) != early):
            raise ValueError(f"wrong contact chronology: {key}")
        yield row
    if len(seen) * len(trial.CELLS) != len(groups) * len(EDGES) * len(prior.ARMS):
        raise ValueError("incomplete set of motion pairs")


def motion_totals(events):
    """Count changed inputs by the first different command, not later on two different paths."""
    by_pair = defaultdict(list)
    for r in events:
        mode = r["condition"]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            by_pair[setting, r["base"], r["cell"], r["arm"]].append(r)
    for (mode, base, cell, arm), batch in by_pair.items():
        early = [r for r in batch if int(r["before_contact"])]
        counts = defaultdict(int)
        for r in early:
            echo, sector = (r[k] not in ("", None) for k in ("first_echo", "first_sector"))
            if not echo and not sector:
                raise ValueError("early action without a different input")
            counts["both" if echo and sector else "echo" if echo else "sector"] += 1
        changed = sum(int(r["changed"]) for r in batch)
        row = dict(condition=mode, base=base, cell=cell, arm=arm, n=len(batch), same=len(batch) - changed,
                   late=changed - len(early), echo_only=counts["echo"], sector_only=counts["sector"],
                   both=counts["both"])
        for k in prior.METRICS[:3]:
            delta = [int(r[k]) for r in batch]
            row[f"added_{k}"], row[f"removed_{k}"] = delta.count(1), delta.count(-1)
        yield row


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
    motions = list(motion_totals(checked_events(out, groups)))
    for name, rows in (("summary", summary), ("coverage", coverage), ("pairs", pairs),
                       ("motions", motions), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["condition"] == "both+mixed":
            print(r["layout"], r["arm"], *(r[k] for k in ("touch", "hit", "clean", "any_load", "post", "wall")))
