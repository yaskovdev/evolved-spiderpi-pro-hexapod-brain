"""Exp341. Reconstruct both interventions and their common prefixes from the saved motions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from robot import cause_report, four_post_report, leg_report, leg_trial, menu_trial, persistence_report
from robot import post_pair_report, region_report, return_scan, route_menu, search_report, speed_loop_trial
from robot import staged_trial as trial, turn_back_report, view_persistence
from robot.mat_replay import write


def route(row, trace):
    if not row["bend"]:
        if row["handoff"] or row["goal"]:
            raise ValueError("waypoint without a route")
        return
    reports, views, _ = post_pair_report.history(trace)
    if row["arm"] != "region":
        scan, bend = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                         views[-1, 11:13], route_menu.Scan("residual", None))
        if scan.goal != int(row["goal"]) or bend != float(row["bend"]):
            raise ValueError("wrong route for the observed scan")
    first = float(row["bend"])
    tick = turn_back_report.handoff(trace, first, int(row["goal"])) if first else None
    if row["handoff"] != ("" if tick is None else str(tick)):
        raise ValueError("wrong first waypoint")


def divergence(a, b):
    tick = leg_trial.match(a, b)
    for k in ("touch", "belly"):
        np.testing.assert_array_equal(a[k][:region_report.STEPS * tick], b[k][:region_report.STEPS * tick])
    if tick == len(a["action"]) == len(b["action"]):
        for k in ("q", "touch", "belly"):
            np.testing.assert_array_equal(a[k], b[k])
        return None
    return int(tick)


def compare(rows, tracks):
    menu_trial.match(tracks["region"], tracks["residual"])
    for a, b in combinations(trial.ARMS[1:], 2):
        leg_trial.match(tracks[a], tracks[b])
    if len({rows[a]["trigger_tick"] for a in trial.SEARCH}) != 1:
        raise ValueError("different first opportunities")
    events = {arm: dict(search_change=None, turn_change=None) for arm in rows}
    for arm in trial.SEARCH:
        base = "residual" if arm == "seek" else "taper"
        tick = divergence(tracks[base], tracks[arm])
        trigger = rows[arm]["trigger_tick"]
        if tick is not None and trigger != str(tick):
            raise ValueError("changed motion outside the first attempted translation")
        if tick is None and trigger and int(trigger) < len(tracks[arm]["action"]):
            raise ValueError("missed a search intervention")
        events[arm]["search_change"] = tick
    for arm, base in trial.TURNS.items():
        if any(rows[base][k] != rows[arm][k] for k in ("mark_tick", "goal", "bend", "handoff")):
            raise ValueError("mismatched first segment")
        handoff = rows[base]["handoff"]
        if handoff:
            tick = four_post_report.change(tracks[base], tracks[arm], int(handoff))
            events[arm]["turn_change"] = tick
        elif divergence(tracks[base], tracks[arm]) is not None:
            raise ValueError("changed motion without a waypoint")
    return events


def motion(row, data, trace, *, errors=None, initial=None, parent=None, original=None, check_route=route,
           search_yaw=None, search_side=None):
    arm = parent or row["arm"]
    model = row["condition"].split("-", 1)[0]
    views = list(search_report.views(row, data, search=trial.SEARCH.get(arm), search_yaw=search_yaw,
                                     search_side=search_side,
                                     hold_parent="spin" if arm == "spinhold" else None))
    if arm in trial.SEARCH:
        d = trace["decision"]
        if (int(row["moved_before"]) and search_side is None
                or len(views) != np.count_nonzero(~np.isfinite(d[:, 11]) & (d[:, -2] <= 0.))):
            raise ValueError("incomplete acquisition history or translation without a mark")
    reports = trace["decision"] if original is None else original
    stats = persistence_report.detections(model, int(row["seed"]), trace["detection"], reports,
                                          errors=errors, initial=initial)
    check_route(row, trace)
    touched = np.flatnonzero(trace["touch"])
    first = round(float(row["first_s"]) * 500) if row["first_s"] else None
    if first != (touched[0] if len(touched) else None):
        raise ValueError("wrong first contact")
    active = [v for v in views if v["active"] and v["sent"]]
    return dict(**stats, searches=len(active), turns=sum(v["turn_deg"] != 0. for v in active),
                first_search=active[0]["tick"] if active else None)


def patch_controls(data, condition, seed, patch, old):
    with np.load(old / f"{condition}-patch-{seed}.npz") as previous:
        for arm in trial.width_pair_trial.CONTROLS:
            region_report.reference(data, previous, arm)
            k = f"{arm}_detection"
            np.testing.assert_array_equal(data[k][:len(previous[k])], previous[k])
    if condition == "independent-ordinary":
        with np.load(patch / f"ordinary-patch-{seed}.npz") as previous:
            for arm in trial.width_pair_trial.CONTROLS:
                for k in speed_loop_trial.FIELDS:
                    name = f"{arm}_{k}"
                    np.testing.assert_array_equal(data[name], previous[name])


def check(job):
    out, patch, old, key, batches = job
    setting, layout, seed = key
    records, traces = [], {}
    for camera, rows in zip(view_persistence.MODELS, batches, strict=True):
        condition = f"{camera}-{setting}"
        contacts = []
        leg_report.audit(list(rows.values()), out, contacts=contacts)
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
        if layout == "patch":
            patch_controls(data, condition, seed, patch, old)
        tracks = traces[camera] = {a: dict(speed_loop_trial.trace(data, a), detection=data[f"{a}_detection"])
                                    for a in trial.ARMS}
        events = compare(rows, tracks)
        for contact in contacts:
            a = contact["arm"]
            stats = motion(rows[a], data, tracks[a])
            records.append(dict(**contact, **stats, **events[a]))
    for a, b in combinations(view_persistence.MODELS, 2):
        for arm in trial.ARMS:
            persistence_report.prefix(traces[a][arm], traces[b][arm])
    return records


def audit(out, patch, old, groups, workers):
    jobs = []
    for condition, layout, seed in groups:
        camera, setting = condition.split("-", 1)
        if camera == "independent":
            batches = [groups[f"{model}-{setting}", layout, seed] for model in view_persistence.MODELS]
            jobs.append((out, patch, old, (setting, layout, seed), batches))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for batch in pool.map(check, jobs) for r in batch]
    write(out / "audit.tsv", records)
