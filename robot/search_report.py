"""Exp324. Separate acquiring the mark from reaching it and rescore complete motions."""
import argparse
from pathlib import Path

import numpy as np

from robot import bend_report, echo_clock, guard_report, leg_report, return_body, search_trial, target_search
from robot.mat_replay import write
from spider import sonar_route

ARMS = (*search_trial.CONTROLS, *target_search.ARMS)


def batches(groups):
    sets = {}
    for (condition, layout, seed), group in groups.items():
        ref = group["simple"]
        if group["still"]["touch"] != "0" or group["still"]["hit"] != "0":
            raise ValueError("bad standing control")
        if condition == "rotated":
            original = groups["ordinary", layout, seed]["simple"]
            if any(ref[k] != original[k] for k in ("walk", "offset", "hidden", "ghost")):
                raise ValueError("changed start or sensor assignment")
        for arm, row in group.items():
            angle = search_trial.rotation(seed) if condition == "rotated" else 0
            if int(row["rotation"]) != angle or bool(row["mark_tick"]) != bool(int(row["confirmed"])):
                raise ValueError("wrong initial orientation or mark")
            if arm in target_search.ARMS:
                if row["moved_before"] != "0" or row["trigger_tick"] != group["search"]["trigger_tick"]:
                    raise ValueError("inconsistent override")
                if not row["trigger_tick"] and any(row[k] != ref[k] for k in ("stop", "contact_s", "hit", "clean")):
                    raise ValueError("changed result without intervention")
        sets.setdefault((condition, layout), []).append(group)
        if layout in return_body.TRANSFER:
            sets.setdefault((condition, "all"), []).append(group)
    return sets


def views(row, z, *, hold_parent=None, search=None, search_yaw=None, search_side=None):
    arm = row["arm"]
    policy = hold_parent or search or arm
    decisions = z[arm + "_decision"]
    actions = z[arm + "_action"]
    signals = z[arm + "_signal"]
    found = np.flatnonzero(np.isfinite(decisions[:, 11]))
    mark = int(decisions[found[0], 0]) if len(found) else None
    if mark != (int(row["mark_tick"]) if row["mark_tick"] else None):
        raise ValueError("wrong confirmation time")
    touch = z[arm + "_touch"][:None if mark is None else mark * 20].any()
    actual = z.get(arm + "_executed", actions) if search_side is not None else actions
    if touch != int(row["touched_before"]) or actual[:mark, 1:3].any() != int(row["moved_before"]):
        raise ValueError("incorrect pre-confirmation score")
    if policy not in target_search.ARMS:
        return
    log = z[arm + "_views"]
    moves = np.flatnonzero(log[:, 1:3].any(axis=1))
    trigger = int(decisions[moves[0], 0]) if len(moves) else None
    if trigger != (int(row["trigger_tick"]) if row["trigger_tick"] else None):
        raise ValueError("incorrect search trigger")
    probe = np.zeros(len(actions), bool)
    if trigger is not None:
        probe[trigger:mark] = True
    np.testing.assert_array_equal(probe, z[arm + "_probe"])
    if (float(row["search_s"]) != probe.sum() / return_body.HZ or actions[probe, 1::2].any()
            or search_side is None and actions[probe, 2].any()):
        raise ValueError("search must end before the approach scan")
    belief = target_search.Belief(policy == "search") if policy in ("search", "nomiss") else None
    for i, entry in enumerate(log):
        tick = int(decisions[i, 0])
        if mark is not None and tick >= mark:
            raise ValueError("search continued with a mark")
        x, y, yaw = signals[tick // echo_clock.EVERY, :3]
        seen, bearing, distance = decisions[i, 1:4]
        active = trigger is not None and tick >= trigger
        angle = entry[4]
        if belief is not None:
            added = belief.observe(i, np.array([x, y]), yaw, bool(seen), bearing, distance)
            if added != entry[3]:
                raise ValueError("wrong blank update")
            if active:
                expected, scores = belief.choose(i)
                np.testing.assert_allclose(entry[4:], np.r_[expected, scores], rtol=0., atol=1e-12)
        if hold_parent and seen and active:
            angle = 0.
        if tick < len(actions):
            command = [sonar_route.turn(angle), 0., 0.] if active else entry[:3]
            if active and search_yaw is not None:
                command[0] = search_yaw[i]
            if active and search_side is not None:
                command[2] = search_side[i]
            np.testing.assert_array_equal(actions[tick, :3], command)
        yield dict(condition=row["condition"], layout=row["layout"], seed=row["seed"], arm=arm,
                   tick=tick, x=x, y=y, yaw=yaw, seen=int(seen), bearing=bearing, distance=distance,
                   forward=entry[1], side=entry[2], blank=int(entry[3]), active=int(active),
                   turn_deg=np.degrees(angle) if active else None, sent=int(tick < len(actions)),
                   **{f"score_{a:.0f}": v if np.isfinite(v) else None
                      for a, v in zip(np.degrees(target_search.TURNS), entry[5:], strict=True)})


def audit(groups, out, prior):
    for (condition, layout, seed), group in groups.items():
        name = f"{condition}-{layout}-{seed}.npz"
        with np.load(out / name) as z:
            if condition != "rotated":
                with np.load(prior / name) as old:
                    for field in old.files:
                        if field.split("_", 1)[0] in search_trial.CONTROLS:
                            np.testing.assert_array_equal(z[field], old[field], err_msg=f"{name} {field}")
            for row in group.values():
                yield from views(row, z)


def report(out, prior, verify):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, search_trial.batches, ARMS)
    bend_report.check([r for r in rows if r["condition"] != "rotated"], prior, search_trial.CONTROLS)
    sets = batches(groups)
    if verify:
        leg_report.audit(rows, out)
        write(out / "views.tsv", list(audit(groups, out, prior)))
    summary, pairs = bend_report.summarize(sets, ARMS)
    for r in summary:
        batch = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update(triggered=sum(bool(x["trigger_tick"]) for x in batch),
                 search_s=sum(float(x["search_s"]) for x in batch),
                 moved_before=sum(int(x["moved_before"]) for x in batch),
                 touched_before=sum(int(x["touched_before"]) for x in batch))
        if r["layout"] in ("all", "patch"):
            print(*(r[k] for k in ("condition", "layout", "arm", "triggered", "confirmed",
                                   "touched_before", "touch", "hit", "clean")))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp320")
    parser.add_argument("--audit", action="store_true", help="check the scored traces and reconstruct the chosen views")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
