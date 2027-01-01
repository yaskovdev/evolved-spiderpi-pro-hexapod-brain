"""Exp391. Check starts and match each intervention to a counterfactual on the same draw."""
import math
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from robot import leg_trial, mirror_trial, placement_trial as trial, transport_trial, watch_audit, window_audit


def clearances(directory):
    import mujoco

    from robot import apartment, echo_room

    for name in trial.DISCS:
        _, scale = trial.reference(directory, name)
        furniture = echo_room.Furniture(scale)
        for watch in ("pilot", "patch"):
            limits = furniture.patch.copy()
            if watch == "pilot":
                limits = np.clip(apartment.PILOT * [scale, -scale], *limits)
            lo, hi = limits
            spec = mujoco.MjSpec()
            furniture.add(spec.worldbody)
            spec.worldbody.add_geom(name="centre", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=[*(lo + hi) / 2, .25], size=[*(hi - lo) / 2, .25])
            m = spec.compile()
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            gaps = {}
            for i, box in enumerate(furniture.boxes):
                points = box.corners()
                y = points[:, 1].min()
                x = points[points[:, 1] == y, 0]
                if x.max() < lo[0] or x.min() > hi[0] or y < lo[1]:
                    raise ValueError("box out of span")
                gaps[f"box{i}"] = max(0., y - hi[1])
            for i, p in enumerate(furniture.legs):
                gaps[f"foot{i}"] = np.linalg.norm(p - np.clip(p, lo, hi)) - echo_room.LEG
            for geom, gap in gaps.items():
                measured = mujoco.mj_geomDistance(m, d, m.geom("centre").id, m.geom(geom).id, 5., None)
                np.testing.assert_allclose(gap, np.maximum(0., measured), atol=1e-6)
                yield dict(walk=name, watch=watch, obstacle=geom, mm=gap * 1000)


def groups(out, pilot):
    from robot import leg_report, speed_loop_report

    index = speed_loop_report.indexed(out / "returns.tsv")
    result = {}
    for seed in trial.PILOT if pilot else trial.SEEDS:
        result[seed] = {}
        for w in trial.WATCHES:
            group = {a: index.pop((trial.CONDITION, w, seed, a)) for a in trial.ARMS}
            for a, r in group.items():
                if r["stop"] not in (*leg_report.STOPS, "edge") or (a == "still") != (r["stop"] == "still"):
                    raise ValueError("invalid termination")
            result[seed][w] = group
    if index:
        raise ValueError("extra placements")
    return result


def start_pose(seed, inputs, *, index=None):
    start, disc, scale, first, raw = inputs
    if index is None:
        index = trial.cell(seed)
    walk, x, y, angle = trial.CELLS[index]
    delta = np.array([start["dx"], start["dy"]])
    position = (disc - delta) / [scale, -scale]
    yaw = math.remainder(start["heading"] - math.degrees(np.angle(complex(*delta))), 360.)
    if (walk != start["walk"] or first is not None or raw is not None or abs(yaw - angle) > 3.
            or np.max(np.abs(position - [x, y])) > 10.):
        raise ValueError("pose outside its grid cell or borrowed observation")
    return dict(seed=seed, cell=index, walk=walk, col=x, row=y, offset=angle, u=position[0], v=position[1],
                actual_deg=yaw, scale=scale, distance=np.linalg.norm(delta))


def before_touch(standard, short):
    from robot import echo_clock, region_report

    a, b = standard, short
    contacts = np.flatnonzero(a["touch"])
    if not len(contacts):
        watch_audit.compare(a, b, True)
        return
    first = int(contacts[0])
    k = first // region_report.STEPS
    np.testing.assert_array_equal(a["q"][:k + 1], b["q"][:k + 1])
    for field in ("touch", "belly"):
        np.testing.assert_array_equal(a[field][:first], b[field][:first])
    for field in ("action", "yaw", "signal", "decision", "queue"):
        count = k + 1 if field in ("action", "yaw") else k // echo_clock.EVERY + 1
        if field in ("decision", "queue"):
            count = k // echo_clock.HZ
        np.testing.assert_array_equal(a[field][:count], b[field][:count], err_msg=field)


def check(job):
    directory, out, seed, batch = job
    leg_trial.controller(directory)
    from robot import gait_envelope, late_trial

    inputs = trial.inputs(directory, seed)
    pose = start_pose(seed, inputs)
    start, disc, scale, _, _ = inputs
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=late_trial.SECONDS)
    model = trial.scene(start, disc, scale, seed, "pilot", "ordinary").physics()
    parts = {i + 1: gait_envelope.NAMES[p] for i, p in gait_envelope.shapes(model)}
    traces, audit = {}, []
    for w, rows in batch.items():
        key = trial.CONDITION, w, seed
        traces[w], records = watch_audit.replay(out, key, "current", rows, inputs, ages, None, room_type=trial.scene)
        digest = sha256((out / mirror_trial.filename(key)).read_bytes()).hexdigest()
        for r in records:
            arm = r["arm"]
            tr, row = traces[w][arm], rows[arm]
            if not np.isclose(float(row["distance"]), pose["distance"], rtol=0., atol=1e-12):
                raise ValueError("wrong distance to mat")
            hit = tr["touch"][tr["touch"] != 0]
            if len(hit):
                index = int(hit[0]) - 1
                name = model.geom(index).name or model.body(model.geom_bodyid[index]).name
                if row["part"] != name:
                    raise ValueError("wrong part touching first")
            audit.append(dict(**r, cell=pose["cell"], part=parts[hit[0]] if len(hit) else "",
                              history_sha256=digest if arm == "still" else ""))
    for a, full in traces["patch"].items():
        n = len(full["action"])
        stop = batch["patch"][a]["stop"]
        crossed, _ = watch_audit.boundary(full["q"][:n + 1], stop, disc, scale, full["initial"], "pilot", n + 1)
        base = traces["pilot"][a]
        window_audit.compare(full, base, stop, batch["pilot"][a]["stop"], crossed, 0)
        before_touch(base, traces["short"][a])
    return pose, audit


def audit(directory, out, batches, workers):
    from robot.mat_replay import write

    jobs = ((directory, out, seed, batch) for seed, batch in batches.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        poses, checks = zip(*pool.map(check, jobs), strict=True)
    write(out / "poses.tsv", poses)
    write(out / "audit.tsv", [r for group in checks for r in group])
