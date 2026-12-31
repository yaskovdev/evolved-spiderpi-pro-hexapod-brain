"""Exp412. Fork SpinHold only at the blank turn. Check and release the full six-leg traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import flank_trial as gate, frozen_sweep_trial, leg_trial, mirror_trial, post_visibility


def strings(row):
    return {k: "" if v is None else str(v) for k, v in row.items()}


def digest(trace):
    h = sha256()
    for name in sorted(trace):
        x = trace[name]
        h.update(f"{name} {x.shape} {x.dtype}".encode())
        h.update(x.tobytes())
    return h.hexdigest()


def walk(job):
    directory, room, key, ref, old = job
    original, trace, delays = post_visibility.motion(directory, room, key)
    from robot import blank_turn, blank_turn_audit as check, return_body, return_walk

    if strings(original) != ref:
        raise ValueError(f"changed SpinHold run: {room} {key}")
    rows, tracks = dict(spinhold=ref), dict(spinhold=trace)
    prefix = check.fork(trace)
    tick = None if prefix is None else prefix[0]
    gaps, counts, sides = check.options(prefix)
    scene = partial(gate.scene, directory=directory, sample=post_visibility.ROOMS[room])
    for arm, side in sides.items():
        scan = blank_turn.Scan(return_walk.SPEEDS, arm)
        row, tracks[arm] = frozen_sweep_trial.motion(
            leg_trial.controller(directory), key, delays, "spinhold", None, make_scene=scene, seconds=gate.SECONDS,
            search_move=scan)
        if ((scan.tried + 1) * return_body.HZ != tick or scan.side != side or scan.gaps != gaps
                or arm == "reveal" and scan.scores != counts):
            raise ValueError("online choice differs from the prefix")
        rows[arm] = strings(dict(row, arm=arm))
    if sides and sides["space"] == sides["reveal"]:
        if digest(tracks["space"]) != digest(tracks["reveal"]):
            raise ValueError("the same side did not give the same motion")
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        audit = list(check.audit(directory, out, room, rows, tracks, delays, tick, sides))
    for r in audit:
        values = strings(r)
        if r["arm"] == "spinhold" and any(values[k] != v for k, v in old.items() if k in r and k != "change_tick"):
            raise ValueError(f"changed control audit: {room} {key}")
        r["digest"] = digest(tracks[r["arm"]])
    decision = dict(room=room, condition=key[0], layout=key[1], seed=key[2], tick=tick,
                    left=gaps.get(1), right=gaps.get(-1), space=sides.get("space"), reveal=sides.get("reveal"))
    for side, name in ((1, "left"), (-1, "right")):
        for slot, value in zip(("echo5", "echo10", "both5", "both10"), counts.get(side, [None] * 4), strict=True):
            decision[name + "_" + slot] = value
    return decision, rows, audit, prefix, tracks


def run(job):
    decision, rows, audit, prefix, _ = walk(job)
    room = decision["room"]
    return (decision, [dict(room=room, **r) for r in rows.values()],
            [dict(room=room, **r) for r in audit], prefix)


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import flank_audit
    from robot.mat_replay import write

    jobs, controls = post_visibility.references(directory)
    out.mkdir(exist_ok=False, parents=True)
    write(out / "blocks.tsv", list(gate.manifest(directory, False)))
    flank_audit.donors(directory, out, False)
    write(out / "controls.tsv", controls)
    decisions, returns, audit, prefixes = [], [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (choice, rows, batch, prefix) in enumerate(pool.map(run, jobs), 1):
            decisions.append(choice)
            returns.extend(rows)
            audit.extend(batch)
            if prefix is not None:
                for name, data in zip(("samples", "walls", "previous"), prefix[1:], strict=True):
                    prefixes[f"{i}_{name}"] = data
            if i % 128 == 0 or i == len(jobs):
                write(out / "choices.tsv", decisions)
                write(out / "returns.tsv", returns)
                write(out / "audit.tsv", audit)
                np.savez_compressed(out / "prefixes.npz", **prefixes)
                print(i, "starts,", len(returns), "motions checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347, exp397 and exp409")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
