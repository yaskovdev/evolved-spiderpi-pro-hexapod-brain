"""Exp348. Independently reconstruct the old sighting, the frame change and the first affected command."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, passage_audit, staged_trial, transport_trial as trial


def original(track, log, reported):
    from robot import echo_clock
    from spider import forage2d

    decisions = track["decision"]
    source = decisions.copy()
    np.testing.assert_array_equal(log[:, 0], reported[:len(source)])
    np.testing.assert_array_equal(log[:, 1], decisions[:, 1])
    source[:, 1:4] = log[:, 1:]
    pose = track["signal"][decisions[:, 0].astype(int) // echo_clock.EVERY, :3]
    # Interpolate a lens in odometry coordinates, not a displacement in the older body frame.
    position = pose[:, 0] + 1j * pose[:, 1]
    heading = np.unwrap(pose[:, 2])
    age = log[1:, 0] + .10
    old = position[1:] - age * np.diff(position)
    yaw = heading[1:] - age * np.diff(heading)
    measured = log[1:, 3] * np.exp(1j * log[1:, 2])
    point = old + (forage2d.CAMERA_X + measured) * np.exp(1j * yaw)
    expected = (point - position[1:]) * np.exp(-1j * heading[1:]) - forage2d.CAMERA_X
    seen = log[1:, 1].astype(bool)
    np.testing.assert_array_equal(source[:1], decisions[:1])
    np.testing.assert_array_equal(source[1:][~seen], decisions[1:][~seen])
    np.testing.assert_allclose(decisions[1:, 2:4][seen],
                               np.column_stack((np.angle(expected), abs(expected)))[seen], rtol=0., atol=1e-12)
    return source


def check(job):
    directory, out, key, rows = job
    leg_trial.controller(directory)
    from robot import centre_audit, leg_report, speed_loop_trial, staged_audit
    from spider import forage2d

    condition, layout, seed = key
    _, setting, _ = condition.split("-")
    delays, ages = trial.clocks(trial.ages(directory), seed, setting)
    with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    controls = {a: rows[a] for a in staged_trial.ARMS}
    tracks, records = centre_audit.motions(controls, out, data, model="nearby")
    row = rows["client"]
    client = dict(speed_loop_trial.trace(data, "client"), detection=data["client_detection"])
    tracks["client"] = client
    for arm, track in tracks.items():
        passage_audit.readings(rows[arm], track, delays=delays)
    contacts = []
    leg_report.audit([row], out, contacts=contacts)
    source = original(client, data["client_original"], ages)
    errors = centre_audit.reconstruct(row, client, model="nearby")
    np.testing.assert_allclose(errors, data["client_error"], rtol=0., atol=1e-12)
    stats = staged_audit.motion(row, data, client, errors=errors, parent="spinhold", original=source)
    records.append(dict(**contacts[0], **stats, search_change=None, turn_change=None))
    base = tracks["spinhold"]
    change = passage_audit.prefix(base, client)
    if change["source"] not in ("", "disc"):
        raise ValueError("first difference was not the transported target")
    count = None if change["first_action"] is None else (source[:, 0] <= change["first_action"]).sum()
    np.testing.assert_array_equal(base["decision"][:count, :11], source[:count, :11])
    np.testing.assert_array_equal(base["detection"][:count], client["detection"][:count])
    corrected = (source[:, 2:4] != client["decision"][:, 2:4]).any(axis=1)
    if bool(corrected.any()) != bool(change["first_read"]):
        raise ValueError("wrong intervention status")
    outside = sum(not forage2d.in_mat_sight(a, d) for a, d in client["decision"][corrected, 2:4])
    event = dict(condition=condition, layout=layout, seed=seed, **change, corrected=corrected.sum(),
                 outside=outside, frames=len(source))
    return records, event


def audit(directory, out, workers):
    leg_trial.controller(directory)
    from robot import staged_report
    from robot.mat_replay import write

    groups = staged_report.index(out, schedule=trial.batches, draw=trial.passage.draw, arms=trial.ARMS)
    jobs = ((directory, out, key, rows) for key, rows in groups.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records, changes = zip(*pool.map(check, jobs))
    write(out / "audit.tsv", [r for batch in records for r in batch])
    write(out / "switches.tsv", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    audit(args.directory, args.out, args.workers)
