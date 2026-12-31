"""Exp364. Rebuild the two chooser histories without thinning the local stop or the physical record."""
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

from robot import closer_audit, delivery_trial as trial, leg_trial, mirror_trial, transport_trial, weak_audit


def index(directory, out, keys):
    from robot import leg_report, speed_loop_report

    groups = {key: {} for key in keys}
    for cell in trial.CELLS:
        rows = speed_loop_report.indexed(trial.folder(directory, out, cell) / "returns.tsv")
        for key, batch in groups.items():
            arms = trial.ROUTES if cell.endswith("-last") else trial.ARMS
            group = batch[cell] = {a: rows.pop((*key, a)) for a in arms[:-1]}
            ref = batch[trial.LONG]["spinhold"]
            if group["spinhold"]["bend"] and float(group["spinhold"]["bend"]) == 0.:
                r = group["lookplan"] = rows.pop((*key, "lookplan"))
                if any(r[k] != group["spinhold"][k] for k in ("bend", "goal", "mark_tick", "trigger_tick")):
                    raise ValueError("different first route")
            elif (*key, "lookplan") in rows:
                raise ValueError("second sweep without a straight departure")
            for a, r in group.items():
                if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "offset", "masked", "hidden", "ghost")):
                    raise ValueError("changed start")
                if r["stop"] not in leg_report.STOPS or (a == "still") != (r["stop"] == "still"):
                    raise ValueError("invalid stop")
        if cell != trial.LONG and rows:
            raise ValueError(f"extra {cell} motions")
    return groups


def chooser(track, delivered):
    """Each report follows a gait tick. Use the absolute clock, independent of the online buffer."""
    from robot import echo_clock, return_body
    from spider import world2d

    signal, actions = track["signal"], track["action"]
    ticks = np.arange(1, len(signal)) * echo_clock.EVERY
    active = actions[ticks - 1, 3].astype(bool)
    if delivered is None:
        return track
    readings = signal.copy()
    missing = 1 + np.flatnonzero(active & (ticks % return_body.HZ != 0))
    readings[missing, :4] = (np.nan, np.nan, np.nan, world2d.SONAR_MAX)
    np.testing.assert_array_equal(delivered, readings[1:, :4][active])
    return dict(track, signal=readings)


def local_stop(row, track, seconds):
    from robot import echo_clock, return_body

    signal, action = track["signal"], track["action"]
    n = len(action)
    if n > seconds * return_body.HZ or row["stop"] in ("still", "timeout") and n != seconds * return_body.HZ:
        raise ValueError("wrong approach deadline")
    if row["stop"] == "still":
        return
    if row["stop"] == "timeout" and len(track["decision"]) != seconds:
        raise ValueError("missing decision at the deadline")
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    close = signal[:, 3] < .25
    braking = close[1:] & (action[ticks[1:] - 1, 1] > 0.)
    if np.any(close[ticks < n] & (action[ticks[ticks < n], 1] > 0.)):
        raise ValueError("forward motion with a close echo")
    if braking.any() and (ticks[1:][braking][0] != n or row["stop"] != "near"):
        raise ValueError("missed local stop")
    if row["stop"] == "near" and (ticks[-1] != n or not close[-1] or n % return_body.HZ and not braking[-1]):
        raise ValueError("unexplained local stop")


def route(row, track):
    from robot import bend_report, return_scan, staged_audit

    staged_audit.route(row, track)
    if not row["bend"]:
        return
    reports, views = bend_report.history(track["action"], track["signal"], track["decision"])
    scan = return_scan.Scan("region", None)
    scan.buffer = reports[-return_scan.BLOCK:]
    x, y, yaw, _ = reports[-1]
    target = views[-1, 11:13]
    scan.axis[0] = yaw + math.atan2(target[1], target[0])
    scan.distance[0] = math.hypot(*target)
    points = scan.route_points(0, x, y)
    if scan.used != int(row["used"]):
        raise ValueError("wrong number of usable reports")
    if row["arm"] == "region":
        bend = scan.choose(0, points)
        if scan.goal != int(row["goal"]) or bend != float(row["bend"]):
            raise ValueError("wrong Region choice")


def clock(long, pilot, old, short):
    from robot import region_report, return_body

    n = len(pilot["action"])
    if n != min(return_body.LIMIT * return_body.HZ, len(long["action"])):
        raise ValueError("changed motion duration")
    complete = n == len(long["action"])
    if not complete and short["stop"] not in ("still", "timeout"):
        raise ValueError("early stop not present in the long trial")
    if complete and (short["stop"] != old["stop"] or short["hit"] != old["hit"]):
        # At the deadline the short trial cannot try to send a new forward demand.
        if (short["stop"], old["stop"], n) != ("timeout", "near", return_body.LIMIT * return_body.HZ):
            raise ValueError("changed stop before the deadline")
    for k in pilot:
        end = None
        if not complete:
            if k in ("touch", "belly"):
                end = n * region_report.STEPS
            elif k == "q":
                end = n + 1
            else:
                end = len(pilot[k])
        np.testing.assert_array_equal(long[k][:end], pilot[k][:end], err_msg=k)
    return int(complete)


def branch(full, last, a, b):
    from robot import region_report, return_body, return_scan

    first = None
    if (a["goal"], a["bend"]) != (b["goal"], b["bend"]):
        if not a["bend"] or not b["bend"] or a["mark_tick"] != b["mark_tick"]:
            raise ValueError("changed availability of the first choice")
        first = int(a["mark_tick"]) + len(return_scan.LOOKS) * return_body.HZ
    elif (a["new_goal"], a["new_bend"]) != (b["new_goal"], b["new_bend"]):
        if not a["new_goal"] or not b["new_goal"] or a["interrupt"] != b["interrupt"]:
            raise ValueError("changed availability of the second choice")
        first = int(a["interrupt"]) + len(return_scan.LOOKS) * return_body.HZ
    tick = int(leg_trial.match(full, last))
    np.testing.assert_array_equal(full["initial"], last["initial"])
    i = np.searchsorted(full["decision"][:, 0], tick, side="right")
    np.testing.assert_array_equal(full["detection"][:i], last["detection"][:i])
    same = tick == len(full["action"]) == len(last["action"])
    for k in ("touch", "belly"):
        end = None if same else tick * region_report.STEPS
        np.testing.assert_array_equal(full[k][:end], last[k][:end])
    if same:
        np.testing.assert_array_equal(full["q"], last["q"])
        if a["stop"] == b["stop"]:
            return first, None
    if first is None or tick < first:
        raise ValueError("motion changed before a different route")
    return first, tick


def replay(folder, key, cell, rows, delays):
    from robot import centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = trial.old.draw(seed, layout)
    mode, seconds = condition.split("-")[-1], trial.CELLS[cell]
    with np.load(folder / mirror_trial.filename(key)) as z:
        data = {k: z[k] for k in z.files if k.split("_", 1)[0] in rows and not k.endswith("_height_mm")}
    loads, records = [], []
    leg_report.audit(list(rows.values()), folder, contacts=loads)
    tracks = {a: dict(speed_loop_trial.trace(data, a), detection=data[a + "_detection"]) for a in rows}
    for load in loads:
        arm = load["arm"]
        row, track = rows[arm], tracks[arm]
        passage_audit.readings(row, track, delays=delays, draw=trial.old.draw, seconds=seconds)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        local_stop(row, track, seconds)
        delivered = data[arm + "_delivered"] if cell.endswith("-last") else None
        view = chooser(track, delivered)
        parent = arm
        if arm == "lookplan":
            parent = "spinhold"
            departure = np.flatnonzero(tracks[parent]["action"][:, 3])[-1] + 1
            if int(row["departure"]) != departure:
                raise ValueError("wrong first departure")
            interrupt, _, _ = closer_audit.second(row, view, departure)
            closer_audit.branch(tracks[parent], track, interrupt)
            view = dict(view, action=view["action"][:departure])
        staged_audit.motion(row, data, view, errors=errors, parent=parent, check_route=route)
        weak_audit.sources(row, dict(track, action=view["action"]), start, posts, mode)
        records.append(dict(cell=cell, **load, first=int(bool(row["bend"])), second=int(bool(row["new_goal"])),
                            local=int(row["stop"] == "near")))
    return records, tracks


def check(job):
    directory, out, key, batch = job
    leg_trial.controller(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    records, comparisons, tracks = [], [], {}
    for cell, rows in batch.items():
        folder = trial.folder(directory, out, cell)
        recs, tracks[cell] = replay(folder, key, cell, rows, delays)
        records.extend(recs)
        if "lookplan" not in rows:
            rows["lookplan"] = rows["spinhold"]
            tracks[cell]["lookplan"] = tracks[cell]["spinhold"]
    for x, y in trial.PAIRS:
        for a in trial.ARMS if (x, y) == (trial.LONG, "pilot-all") else trial.ROUTES:
            args = tracks[x][a], tracks[y][a], batch[x][a], batch[y][a]
            complete = choice = change = None
            if trial.CELLS[x] != trial.CELLS[y]:
                complete = clock(*args)
            else:
                choice, change = branch(*args)
            comparisons.append(dict(condition=key[0], layout=key[1], seed=key[2], arm=a, base=x, cell=y,
                                    complete=complete, choice=choice, change=change))
    return records, comparisons


def audit(directory, out, groups, workers):
    from robot.mat_replay import write

    records, comparisons = [], []
    jobs = ((directory, out, key, group) for key, group in groups.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (batch, pairs) in enumerate(pool.map(check, jobs), 1):
            records.extend(batch)
            comparisons.extend(pairs)
            if i % 128 == 0:
                print(i, "starts checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
    write(out / "switches.tsv", comparisons)
