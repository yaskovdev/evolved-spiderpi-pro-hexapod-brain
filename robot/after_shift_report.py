"""Exp413. Count choices made from odometry separately from alternatives found in hindsight."""
import argparse
import math
from pathlib import Path

from robot import blank_turn_report as prior, flank_report, leg_trial

CONTROLS = (*prior.BASES, "pause", "space", "reveal")
METHODS = ("straight", "cross", "stay")
ARMS = (*CONTROLS, *METHODS)


def replay(history, decision):
    from robot import echo_clock

    samples, views, actions = history
    departure = int(decision["departure"])
    if (departure != len(actions) or views[-1, 0] != departure or
            (len(samples) - 1) * echo_clock.EVERY != departure):
        raise ValueError("wrong departure history")
    x, y, yaw, _ = samples[-1]
    x0, y0 = samples[int(decision["tick"]) // echo_clock.EVERY, :2]
    angle = yaw + math.atan2(views[-1, 12], views[-1, 11])
    shift = (y - y0) * math.cos(angle) - (x - x0) * math.sin(angle)
    if not math.isclose(shift, float(decision["transverse_m"]), rel_tol=0., abs_tol=1e-12):
        raise ValueError("wrong transverse displacement")
    expected = ("hold+36", "hold-36") if shift else ("reveal", "reveal")
    if shift < 0.:
        expected = expected[::-1]
    if (decision["stay"], decision["cross"]) != expected:
        raise ValueError("wrong sided routes")


def alternatives(g, paths):
    """A missing choice cannot rescue a failure. Keep the default in the attainable bounds."""
    ref = g["reveal"]
    moved = bool(g["choice"]["reveal"])
    active = moved and bool(ref["bend"])
    choices = [a for a in paths if active and int(g[a]["clean"])]
    clear = not int(ref["touch"]) or (active and any(not int(g[a]["touch"]) for a in paths))
    new = int(ref["touch"]) and not int(g["spinhold"]["touch"])
    return dict(stepped=int(moved), active=int(active), clean_labels=",".join(choices),
                clean_bound=int(bool(choices) or int(ref["clean"])), touch_floor=int(not clear),
                unchanged_touch=int(not active and not clear), new_touch=int(new),
                rescued=int(new and bool(choices)), clear_only=int(new and clear and not choices),
                still_touch=int(new and not clear),
                **{a + "_rescue": int(new and int(g[a]["clean"])) for a in METHODS})


def paired(left, right, paths):
    from robot import post_pair_report, shared_report

    histories = left["history"], right["history"]
    both = all(h is not None for h in histories)
    same = both and post_pair_report.same_inputs(*histories)
    if same and any(left[a]["arm"] != right[a]["arm"] for a in METHODS):
        raise ValueError("different actions on identical histories")
    common = (shared_report.common((left, right), paths) if both else
              dict(labels="", common=0, missing=0, conflict=0))
    return dict(both=int(both), same=int(same), **common,
                **{a: int(both and int(left[a]["clean"]) and int(right[a]["clean"])) for a in METHODS})


def collect(directory, out):
    from robot import early_routes, guard_report, midpost_report, post_pair_report, post_visibility, region_report

    root = directory.parent / "exp412"
    sets = prior.collect(directory, root)
    midpost_report.check_prior(root / "summary.tsv", sets, prior.METRICS, CONTROLS)
    rows, audits = (prior.indexed(out / f"{f}.tsv") for f in ("returns", "audit"))
    decisions = guard_report.read(out / "choices.tsv")
    choices = {(r["room"], *region_report.key(r)): r for r in decisions}
    if len(choices) != len(decisions):
        raise ValueError("duplicate step")
    histories = {room: post_pair_report.load(out / f"{room}.npz") for room in post_visibility.ROOMS}
    for (_, room), batch in sets.items():
        for g in batch:
            old = g["choice"]
            key = region_report.key(old)
            g["history"] = None
            ref = g["reveal"]
            g.update(dict.fromkeys(METHODS, ref))
            if not old["reveal"]:
                continue
            decision = choices.pop((room, *key))
            if decision["tick"] != old["tick"] or decision["side"] != old["reveal"]:
                raise ValueError("wrong time or side of step")
            label = room, *key, "reveal"
            if (any(ref[k] != v for k, v in rows.pop(label).items()) or
                    audits.pop(label) != dict(ref["audit"], change_tick="")):
                raise ValueError("changed reference or audit")
            if not ref["bend"]:
                if any(decision[k] for k in ("departure", "transverse_m", "stay", "cross")):
                    raise ValueError("choice without a departure")
                continue
            g["history"] = histories[room].pop(key)
            replay(g["history"], decision)
            for a, (bend, _) in early_routes.PATHS.items():
                label = room, *key, a
                row, check = rows.pop(label), audits.pop(label)
                if (float(row["bend"]) != bend or any(row[k] != ref[k] for k in
                        ("mark_tick", "trigger_tick", "goal", "scan_s", "heading", "distance", "masked", "ghost"))
                        or check["change_tick"] and int(check["change_tick"]) < int(decision["departure"])):
                    raise ValueError("different search, start or route")
                g[a] = prior.score(row, check)
            for arm in ("stay", "cross"):
                g[arm] = g[decision[arm]]
    if rows or audits or choices or any(histories.values()):
        raise ValueError("extra walk or decision")
    return sets


def report(directory, out):
    leg_trial.controller(directory)
    from robot import early_routes, width_pair_report
    from robot.mat_replay import write

    sets = collect(directory, out)
    contrasts = [(arm, base) for arm in METHODS for base in ARMS[:ARMS.index(arm)]]
    cases, pairs, changes = [], [], []
    for (condition, room), batch in sets.items():
        by_seed = {}
        for g in batch:
            c = g["choice"]
            seed = int(c["seed"])
            by_seed.setdefault(seed, {})[c["layout"].split("-")[0]] = g
            cases.append(dict(condition=condition, room=room, layout=c["layout"], seed=seed,
                              **alternatives(g, early_routes.PATHS)))
        for seed, pair in by_seed.items():
            pairs.append(dict(condition=condition, room=room, seed=seed,
                              **paired(pair["left"], pair["right"], early_routes.PATHS)))
        for arm, base in contrasts:
            changes.append(dict(condition=condition, room=room, n=len(batch), arm=arm, base=base,
                                **prior.transitions(batch, arm, base)))
    write(out / "options.tsv", cases)
    write(out / "pairs.tsv", pairs)
    write(out / "changes.tsv", changes)
    write(out / "summary.tsv", list(flank_report.totals(sets, prior.METRICS, arms=ARMS)))
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=413, contrasts=contrasts,
                                                                 metrics=prior.METRICS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
