"""Exp340. Reconstruct the first turn, compare the executed commands and score all starts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, four_post_trial as trial, guard_report, leg_report, leg_trial
from robot import menu_trial, post_pair_report, region_report, speed_loop_report, speed_loop_trial
from robot import turn_back_report, width_pair_report
from robot.mat_replay import write

CONTRASTS = tuple((a, b) for a in trial.RULES for b in ("residual", "region", "slow", "stock"))
METRICS = (*width_pair_report.METRICS, "any_load", "any_clean", "held", "held_clean")


def index(patch, out):
    groups = {(c, layout, first + i): {} for c, layout, first, n in trial.batches() for i in range(n)}
    for r in guard_report.read(out / "returns.tsv"):
        g = groups[region_report.key(r)]
        if r["arm"] in g:
            raise ValueError("duplicate motion")
        g[r["arm"]] = r
    for key, g in groups.items():
        ref = g.get("residual")
        if not ref or g.keys() != set(trial.ARMS if ref["handoff"] else trial.BASES):
            raise ValueError(f"wrong motions on {key}")
        start = ("walk", "heading", "distance", "masked", "hidden", "ghost", "offset")
        origin = ref if key[1] == "patch" else groups["drag-ordinary", "seat", key[2]]["region"]
        for arm, r in g.items():
            if any(r[k] != origin[k] for k in start):
                raise ValueError(f"unmatched start on {key}")
            if arm not in ("still", "stock", "slow"):
                fields = ("goal", "used", "gap", "scan_s", "intrusion_cm")
                if any(r[k] != ref[k] for k in fields) or bool(r["bend"]) != bool(ref["bend"]):
                    raise ValueError(f"changed look on {key}")
            if arm in trial.RULES and any(r[k] != ref[k] for k in ("bend", "handoff")):
                raise ValueError(f"changed first segment on {key}")
        if int(g["still"]["touch"]) or float(g["still"]["loaded"]):
            raise ValueError("nonzero standing control")
    width_pair_report.check_starts(patch, {k: g for k, g in groups.items() if k[1] == "patch"})
    return groups


def change(ref, track, handoff):
    tick = leg_trial.match(ref, track)
    if tick < handoff:
        raise ValueError("motion changed before the first waypoint")
    np.testing.assert_array_equal(ref["action"][:tick], track["action"][:tick])
    for k in ("belly", "touch"):
        np.testing.assert_array_equal(ref[k][:tick * region_report.STEPS], track[k][:tick * region_report.STEPS])
    if len(ref["action"]) == len(track["action"]) == tick:
        for k in ("q", "touch", "belly"):
            np.testing.assert_array_equal(ref[k], track[k])
        return None
    return tick


def audit(patch, out, groups):
    loads, events, histories = [], [], {}
    leg_report.audit([r for g in groups.values() for r in g.values()], out, contacts=loads)
    for key, g in groups.items():
        c, layout, seed = key
        name = f"{c}-{layout}-{seed}.npz"
        with np.load(out / name) as z:
            tracks = {a: speed_loop_trial.trace(z, a) for a in g}
        if layout == "patch":
            with np.load(patch / name) as old:
                for a in trial.width_pair_trial.CONTROLS:
                    for k, data in speed_loop_trial.trace(old, a).items():
                        np.testing.assert_array_equal(tracks[a][k], data, err_msg=f"{name} {a} {k}")
        for arm, r in g.items():
            touches = np.flatnonzero(tracks[arm]["touch"])
            first = round(500 * float(r["first_s"])) if r["first_s"] else None
            if first != (int(touches[0]) if len(touches) else None):
                raise ValueError("wrong first contact time")
        ref = tracks["residual"]
        menu_trial.match(tracks["region"], ref)
        if g["residual"]["bend"]:
            histories[key] = post_pair_report.history(ref)
            for arm in ("region", "residual", *trial.RULES):
                if arm not in tracks:
                    continue
                if not post_pair_report.same_inputs(histories[key], post_pair_report.history(tracks[arm])):
                    raise ValueError(f"different observations before departure on {key}")
                bend = float(g[arm]["bend"])
                tick = turn_back_report.handoff(tracks[arm], bend, int(g[arm]["goal"])) if bend else None
                if g[arm]["handoff"] != ("" if tick is None else str(tick)):
                    raise ValueError(f"wrong handoff: {key} {arm}")
        for arm in trial.RULES:
            tick = change(ref, tracks[arm], int(g[arm]["handoff"])) if arm in g else None
            events.append(dict(condition=c, layout=layout, seed=seed, arm=arm, tick=tick))
    post_pair_report.save(out / "departures.npz", histories)
    write(out / "belly.tsv", loads)
    write(out / "events.tsv", events)


def timing(ref, alt, tick):
    lead = None
    if tick != "":
        if not ref["handoff"] or int(tick) < int(ref["handoff"]):
            raise ValueError("early change")
        if ref["first_s"]:
            lead = (round(500 * float(ref["first_s"])) - int(tick) * region_report.STEPS) / 500
    touched, new = int(ref["touch"]), int(alt["touch"])
    if tick == "" and any(ref[k] != alt[k] for k in ("touch", "contact_s", "any_load", "held")):
        raise ValueError("changed physical outcome without changed commands")
    if touched and not new and (lead is None or lead < 0.):
        raise ValueError("prevented an earlier contact")
    return dict(tick=tick, changed=int(tick != ""), lead_s=lead, before=int(lead is not None and lead > 0.),
                late=int(lead is not None and lead <= 0.), no_change=int(touched and tick == ""),
                removed=int(touched and not new), added=int(not touched and new))


def collect(groups, out):
    contacts = speed_loop_report.indexed(out / "belly.tsv")
    events = speed_loop_report.indexed(out / "events.tsv")
    sets, times, options = defaultdict(list), [], []
    for key, g in groups.items():
        c, layout, seed = key
        ref = g["residual"]
        for arm, r in g.items():
            sample = contacts.pop((*key, arm))
            walking, lowering = (int(sample[k]) > 0 for k in ("walking_ms", "lowering_ms"))
            held, clear = float(r["loaded"]) >= .5, not int(r["touch"])
            if (held and not lowering) or (arm == "still" and (walking or lowering)):
                raise ValueError("inconsistent belly contact")
            r.update(walking=int(walking), lowering=int(lowering), any_load=int(walking or lowering), held=int(held),
                     any_clean=int(clear and (walking or lowering)), held_clean=int(clear and held))
        identity = dict(condition=c, layout=layout, seed=seed, walk=ref["walk"], bend=ref["bend"],
                        goal=ref["goal"], handoff=ref["handoff"], first_s=ref["first_s"])
        for arm in trial.RULES:
            alt = g.setdefault(arm, ref)
            event = events.pop((*key, arm))
            times.append(dict(**identity, arm=arm, **timing(ref, alt, event["tick"])))
        choices = ("residual", *trial.RULES)
        safe = [a for a in choices if not int(g[a]["touch"])]
        clean = [a for a in safe if int(g[a]["clean"])]
        options.append(dict(**identity, touch=ref["touch"], clean=ref["clean"], safe_arms=",".join(safe),
                            clean_arms=",".join(clean), preventable=int(int(ref["touch"]) and bool(safe)),
                            rescued=int(int(ref["touch"]) and bool(clean)),
                            recoverable=int(not int(ref["clean"]) and bool(clean))))
        sets[c, layout].append(g)
        if layout != "patch":
            sets[c, "all"].append(g)
    if contacts or events:
        raise ValueError("unmatched audit records")
    return sets, times, options


def report(patch, out, verify):
    groups = index(patch, out)
    if verify:
        audit(patch, out, groups)
    motions = sum(map(len, groups.values()))
    sets, times, options = collect(groups, out)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for row in summary:
        batch = sets[row["condition"], row["layout"]]
        for k in ("walking", "lowering", "any_load", "any_clean", "held", "held_clean"):
            row[k] = sum(g[row["arm"]][k] for g in batch)
    intervals = width_pair_report.intervals(sets, seed=340, contrasts=CONTRASTS, metrics=METRICS)
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", list(intervals)),
                       ("timing", times), ("options", options)):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", motions, "walks,", sum(r["changed"] for r in times), "changed commands")
    for row in summary:
        if row["layout"] in ("all", "patch") and row["arm"] in ("region", "residual", *trial.RULES):
            print(*(row[k] for k in ("condition", "arm", "touch", "hit", "clean", "any_load", "contact_s")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path, help="exp315")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="reconstruct waypoint changes and 500 Hz loads")
    args = parser.parse_args()
    report(args.patch, args.out, args.audit)
