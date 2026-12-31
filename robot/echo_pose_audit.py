"""Exp382. Rebuild each delivered reading and verify the original walk before scoring the new choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import delivery_audit, early_trial, echo_pose_trial as trial, leg_trial, mirror_trial
from robot import rank_trial, transport_trial, weak_audit

PAIRS = (("all", "batch"), ("prior", "snapshot"), ("all", "last"), ("all", "prior"),
         ("all", "snapshot"), ("last", "prior"), ("last", "snapshot"))


def index(directory, out, split):
    from robot import echo_pose, frozen_sweep_report, leg_report, speed_loop_report

    prior = trial.reference(directory, split)
    original = rank_trial.index(prior, split)
    frozen_sweep_report.join(prior, original, extras=())
    groups = {key: {} for key in original}
    for cell in echo_pose.CELLS:
        rows = speed_loop_report.indexed(out / cell / "returns.tsv")
        for key, batch in groups.items():
            group = batch[cell] = {a: rows.pop((*key, a)) for a in trial.ROUTES}
            for arm, row in group.items():
                ref = original[key]["spinhold" if arm == "rank" else arm]
                if any(ref[k] != row[k] for k in ("walk", "distance", "heading", "masked", "offset", "hidden",
                                                  "ghost", "mark_tick", "trigger_tick", "scan_s")):
                    raise ValueError(f"changed approach: {key} {cell} {arm}")
                if row["stop"] not in leg_report.STOPS or row["stop"] == "still":
                    raise ValueError("invalid stop")
                choosing = arm == "rank" and bool(ref["bend"])
                if bool(row["bend"]) != bool(ref["bend"]) or bool(row["choice"]) != choosing:
                    raise ValueError("changed opportunity to choose")
                if cell == "all":
                    old = original[key][row["choice"] or ("spinhold" if arm == "rank" else arm)]
                    if any(v != old[k] for k, v in row.items() if k not in ("arm", "choice")):
                        raise ValueError("All did not reproduce the original route")
        if rows:
            raise ValueError("extra online trials")
    return groups, original


def delivered(cell, trace, saved):
    """Use absolute tick numbers, independently of the pending list in the policy."""
    from robot import echo_clock, return_body
    from spider import world2d

    signal = trace["signal"].copy()
    ticks = np.arange(1, len(signal)) * echo_clock.EVERY
    steps = ticks[trace["action"][ticks - 1, 3].astype(bool)]
    ends = steps[steps % return_body.HZ == 0] // echo_clock.EVERY
    rows = []
    for end in ends:
        first = end - return_body.HZ // echo_clock.EVERY + 1
        for i in range(first, end + 1):
            if cell == "batch":
                signal[i, :3] = signal[end, :3]
            elif cell == "snapshot" and i == end:
                signal[i, 3] = trace["signal"][end - 1, 3]
            elif cell in ("prior", "last", "snapshot") and i != end - int(cell == "prior"):
                signal[i, 3] = world2d.SONAR_MAX
            rows.append(signal[i, :4])
    np.testing.assert_array_equal(saved, np.asarray(rows).reshape(-1, 4))
    return dict(trace, signal=signal)


def offsets(row):
    from robot import early_routes

    if not row["bend"]:
        return None
    first = float(row["bend"])
    return early_routes.PATHS.get(row["choice"], (first, first if row["arm"] == "region" else first / 2))


def compare(a, b, x, y):
    from robot import return_body, return_scan, staged_audit

    if bool(a["bend"]) != bool(b["bend"]) or a["mark_tick"] != b["mark_tick"]:
        raise ValueError("not the same choice window")
    goal, path = a["goal"] != b["goal"], offsets(a) != offsets(b)
    tick = staged_audit.divergence(x, y)
    if tick is not None:
        if not (goal or path) or tick < int(a["mark_tick"]) + len(return_scan.LOOKS) * return_body.HZ:
            raise ValueError("motion changed before a different choice")
    elif a["stop"] != b["stop"]:
        raise ValueError("different termination without a command change")
    return dict(goal=int(goal), path=int(path), tick=tick)


def route(row, view, inputs, predict):
    from robot import post_pair_report, rank_routes, return_scan, turn_back_report

    if row["arm"] != "rank" or not row["bend"]:
        delivery_audit.route(row, view)
        return
    history = post_pair_report.history(view)
    scan = rank_routes.replay(history, predict)
    np.testing.assert_array_equal(scan.inputs, inputs)
    if scan.choice != row["choice"] or scan.used != int(row["used"]) or scan.goal != int(row["goal"]):
        raise ValueError("wrong choice from delivered reports")
    first, second = offsets(row)
    if first != float(row["bend"]) or first * scan.second_fraction != second:
        raise ValueError("wrong offsets")
    if scan.choice == "spinhold" and first != scan.original:
        raise ValueError("wrong original route")
    tick = turn_back_report.handoff(view, first, scan.goal) if first else None
    if row["handoff"] != ("" if tick is None else str(tick)):
        raise ValueError("wrong handoff")
    if len(scan.buffer) != return_scan.BLOCK:
        raise ValueError("incomplete sweep")


def check(job):
    directory, out, prior, key, batch = job
    leg_trial.controller(directory)
    from robot import centre_audit, echo_pose, leg_report, passage_audit, speed_loop_trial, staged_audit

    predict = trial.model(directory)
    condition, layout, seed = key
    start, posts, _, _ = rank_trial.draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=early_trial.SECONDS)
    records, changes, tracks = [], [], {}
    name = mirror_trial.filename(key)
    for cell in echo_pose.CELLS:
        folder, rows = out / cell, batch[cell]
        loads = []
        leg_report.audit(list(rows.values()), folder, contacts=loads)
        with np.load(folder / name) as z:
            data = dict(z)
        tracks[cell] = {}
        for load in loads:
            arm = load["arm"]
            parent = "spinhold" if arm == "rank" else arm
            row = rows[arm]
            trace = dict(speed_loop_trial.trace(data, arm), detection=data[arm + "_detection"])
            tracks[cell][arm] = trace
            passage_audit.readings(row, trace, draw=rank_trial.draw, delays=delays, seconds=early_trial.SECONDS)
            errors = centre_audit.reconstruct(row, trace, model="nearby")
            np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
            weak_audit.sources(row, trace, start, posts, condition.split("-")[-1])
            delivery_audit.local_stop(row, trace, early_trial.SECONDS)
            view = delivered(cell, trace, data[arm + "_delivered"])
            staged_audit.motion(row, data, view, errors=errors, parent=parent,
                                check_route=lambda r, t: route(r, t, data.get("rank_inputs"), predict))
            records.append(dict(cell=cell, **load))
        if cell == "all":
            with np.load(prior / name) as old:
                for arm, row in rows.items():
                    source = row["choice"] or ("spinhold" if arm == "rank" else arm)
                    for k, v in data.items():
                        role, field = k.split("_", 1)
                        if role == arm and field not in ("inputs", "delivered"):
                            np.testing.assert_array_equal(old[f"{source}_{field}"], v, err_msg=f"{key} {k}")
    for x, y in PAIRS:
        for arm in trial.ROUTES:
            change = compare(batch[x][arm], batch[y][arm], tracks[x][arm], tracks[y][arm])
            changes.append(dict(condition=condition, layout=layout, seed=seed, arm=arm, base=y, cell=x, **change))
    for cell, g in batch.items():
        change = compare(g["rank"], g["spinhold"], tracks[cell]["rank"], tracks[cell]["spinhold"])
        changes.append(dict(condition=condition, layout=layout, seed=seed, arm="rank", base="spinhold",
                            cell=cell, **change))
    return records, changes


def choices(histories, predict):
    """No trial rows, simulator state or responses to the chosen path."""
    from robot import echo_pose, rank_routes, return_scan
    from spider import world2d

    for (condition, layout, seed), (reports, views, actions) in histories.items():
        block = reports[-return_scan.BLOCK:]
        valid = (block[:, 3] > 0.) & (block[:, 3] < world2d.SONAR_MAX)
        for cell in echo_pose.CELLS:
            copy = reports.copy()
            copy[-len(block):] = echo_pose.deliver(block, cell)
            scan = rank_routes.replay((copy, views, actions), predict)
            angles = block[:, 2].reshape(-1, return_scan.RATE)
            error = np.abs(np.degrees(angles[:, -1:] - angles))
            mask = valid.reshape(angles.shape)
            yield dict(condition=condition, layout=layout, seed=seed, cell=cell, goal=scan.goal, bend=scan.original,
                       choice=scan.choice, used=scan.used, valid=int(valid.sum()), outside=int((error[mask] > 8).sum()),
                       fourth=int(mask[:, -2].sum()), outside_fourth=int((error[mask[:, -2], -2] > 8).sum()))


def verify_choices(groups, rows):
    expected = {(*key, cell) for key, batch in groups.items() for cell, g in batch.items() if g["rank"]["bend"]}
    for row in rows:
        key = row["condition"], row["layout"], int(row["seed"])
        cell = row["cell"]
        expected.remove((*key, cell))
        ref, rank = (groups[key][cell][a] for a in ("spinhold", "rank"))
        if (rank["choice"] != row["choice"] or float(ref["bend"]) != float(row["bend"])
                or any(int(r[k]) != int(row[k]) for r in (ref, rank) for k in ("goal", "used"))):
            raise ValueError("different online and withheld choices")
    if expected:
        raise ValueError("missing withheld choice")


def main(directory, out, split, workers, only):
    leg_trial.controller(directory)
    from robot import post_pair_report
    from robot.mat_replay import write

    prior = trial.reference(directory, split)
    histories = post_pair_report.load(prior / "histories.npz")
    rows = list(choices(histories, trial.model(directory)))
    out.mkdir(exist_ok=True, parents=True)
    write(out / "choices.tsv", rows)
    if only:
        return
    groups, _ = index(directory, out, split)
    verify_choices(groups, rows)
    jobs = ((directory, out, prior, key, batch) for key, batch in groups.items())
    records, changes = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (a, b) in enumerate(pool.map(check, jobs), 1):
            records.extend(a)
            changes.extend(b)
            if i % 32 == 0 or i == len(groups):
                print(i, "starts checked,", len(records), "online motions", flush=True)
    for cell in next(iter(groups.values())):
        write(out / cell / "audit.tsv", [r for r in records if r["cell"] == cell])
    write(out / "changes.tsv", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--choices-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, "pilot" if args.pilot else "test", args.workers, args.choices_only)
