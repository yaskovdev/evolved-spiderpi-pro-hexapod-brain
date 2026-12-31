"""Exp365. Score the frozen gait transforms against the old observations at their original times."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import echo_clock, guard_report, motion_replay, turn_bearings, turn_inputs, turn_response as fit
from robot.mat_replay import write
from spider import step_guard


def frozen(out):
    rows = guard_report.read(out / "fixed.tsv")
    expected = fit.select(guard_report.read(out / "grid.tsv"))
    if [(r["model"], float(r["gain"]), int(r["delay"])) for r in rows] != [
            (k, *v) for k, v in expected.items()]:
        raise ValueError("changed frozen transform")
    return expected


def simulate(models, start, seed, command, ticks):
    poses, estimates, sensors, motions = {}, {}, {}, {}
    for name, (gain, delay) in models.items():
        if (gain, delay) not in motions:
            motions[gain, delay] = fit.walk(start, seed, fit.transform(command, gain, delay))
        poses[name], spin = motions[gain, delay]
        estimates[name] = fit.angles(poses[name], ticks)
        sensors[name] = spin[ticks]
    estimates["rate"] = np.degrees(np.cumsum(command[:, 0])[ticks - 1] * step_guard.TURN / echo_clock.HZ)
    estimates["still"] = np.zeros(len(ticks))
    return poses, estimates, sensors


def scores(key, command, ticks, refs, estimates, sensors):
    cuts, walks = [], []
    for i, tick in enumerate(ticks):
        cuts.append(dict(**key, tick=tick, command=command[tick - 1, 0], gyro=refs["gyro"][i],
                         **{k: series[i] for k, series in estimates.items()},
                         **{"sensor_" + k: series[i] for k, series in sensors.items()}))
    for label, reference in refs.items():
        for name, angle in estimates.items():
            walks.append(dict(**key, reference=label, model=name,
                              **turn_bearings.score(ticks, reference, angle)))
    for name, spin in sensors.items():
        walks.append(dict(**key, reference="own_body", model=name,
                          **turn_bearings.score(ticks, estimates[name], spin)))
    return cuts, walks


def steady(root, models):
    old = {(r["group"], r["turn"], int(r["tick"])): r for r in guard_report.read(root / "exp363/cuts.tsv")}
    banks = (turn_inputs.scale(root / "exp363/scale.npz"), turn_inputs.ranges(root / "exp307"))
    for j, (group, bank) in enumerate(zip(("scale", "range"), banks, strict=True)):
        for i, (name, turn, ticks, refs) in enumerate(bank):
            seed = turn_bearings.FIRST + j * 8 + i
            command = fit.steady(turn, ticks)
            _, estimates, sensors = simulate(models, fit.FLOOR, seed, command, ticks)
            prior = [old.pop((group, name, k)) for k in ticks]
            for field, data in (("gyro", refs["gyro"]), ("body", estimates["body"]), ("sensor", sensors["body"]),
                                ("rate", estimates["rate"])):
                np.testing.assert_allclose(data, [float(r[field]) for r in prior], atol=1e-8, rtol=0.)
            key = dict(group=group, turn=name, seed=seed)
            yield scores(key, command, ticks, refs if group == "range" else dict(gyro=refs["gyro"]), estimates, sensors)
    if old:
        raise ValueError("incomplete turn comparison")


def phone(key, poses, track, old):
    times = track[[0, -1], 0]
    real = motion_replay.local(track[:, 1:])[-1]
    for shift in motion_replay.SHIFTS:
        a, b = (round(t * echo_clock.HZ) for t in times + shift)
        if b >= len(poses["body"]):
            continue
        for model, raw in poses.items():
            pred = motion_replay.local(raw[a:b + 1])[-1]
            result = dict(first=times[0], last=times[1], turn=real[2], predicted_turn=pred[2],
                          error_deg=abs(math.remainder(pred[2] - real[2], 360.)),
                          error_cm=100 * np.linalg.norm(pred[:2] - real[:2]),
                          projected_cm=100 * np.linalg.norm(pred[:2] - real[:2] * (1. - .16 / 1.8)))
            if model in ("legacy", "gyro", "still"):
                previous = old.pop((key["turn"], shift, "gait" if model == "legacy" else model))
                np.testing.assert_allclose(list(result.values()), [float(previous[k]) for k in result],
                                           rtol=0., atol=1e-8)
            yield dict(group=key["group"], walk=key["turn"], seed=key["seed"], model=model, shift=shift, **result)


def mixed(root, models, fixes):
    old = {(r["walk"], float(r["shift"]), r["model"]): r
           for r in guard_report.read(root / "exp309/motion.tsv") if r["model"] in ("gait", "gyro", "still")}
    archive = {r["walk"]: r for r in guard_report.read(root / "exp309/recordings.tsv")}
    for group, name, start, seed, rec in motion_replay.recordings(root / "exp297", root / "exp309"):
        key = dict(group=group, turn=name, seed=seed)
        n = len(rec["command"])
        track, missing = motion_replay.interval(rec["track"], n)
        source = archive.pop(name)
        if (source["group"], int(source["ticks"]), int(source["fixes"]), source["excluded"]) != (
                group, n, len(rec["track"]), missing):
            raise ValueError(f"different recording on {name}")
        ticks = turn_inputs.ticks(min(n, 4 * echo_clock.HZ))
        count = ticks[-1]
        if track is not None:
            count = max(count, min(n, round((track[-1, 0] + max(motion_replay.SHIFTS)) * echo_clock.HZ)))
        command, rates = rec["command"][:count], rec["yaw_rate"][:count]
        if not np.isfinite(command).all() or not np.isfinite(rates).all():
            raise ValueError("incomplete motion record")
        refs = dict(gyro=np.cumsum(rates)[ticks - 1] / echo_clock.HZ)
        poses, estimates, sensors = simulate(models, start, seed, command, ticks)
        if track is not None:
            poses["still"] = np.zeros_like(poses["body"])
            poses["legacy"], _ = fit.walk(start, seed, command, refresh=False)
            poses["gyro"] = motion_replay.odometry(command, rates, False)
            np.testing.assert_allclose(poses["gyro"][ticks, 2], refs["gyro"], atol=1e-10, rtol=0.)
            fixes.extend(phone(key, poses, track, old))
        yield scores(key, command, ticks, refs, estimates, sensors)
    if old or archive:
        raise ValueError("incomplete mixed motion comparison")


def measure(root, out):
    models = frozen(out)
    cuts, walks, fixes = [], [], []
    for bank in (steady(root, models), mixed(root, models, fixes)):
        for readings, batch in bank:
            cuts.extend(readings)
            walks.extend(batch)
    if (sum(r["group"] in ("scale", "range") for r in cuts) != 369 or
            sum(r["model"] == "legacy" and r["shift"] == 0 for r in fixes) != 21):
        raise ValueError("lost original reference cases")
    table = list(turn_bearings.summary(walks))
    write(out / "cuts.tsv", cuts)
    write(out / "turns.tsv", walks)
    write(out / "summary.tsv", table)
    write(out / "phone.tsv", fixes)
    for r in table:
        if r["reference"] == "gyro":
            print(r["group"], r["model"], r["turns"], r["cuts"], *(round(r[k], 4) for k in ("mae", "within")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs with exp297, exp307, exp309 and exp363")
    parser.add_argument("out", type=Path, help="directory with frozen Scale choices")
    args = parser.parse_args()
    measure(args.root, args.out)
