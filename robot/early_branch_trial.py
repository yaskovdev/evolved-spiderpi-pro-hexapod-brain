"""Exp425. Replay Reveal and exercise every early replacement in the six-leg loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_report, blank_turn_trial, flank_trial as gate, frozen_sweep_trial, leg_trial
from robot import mirror_trial, post_visibility, shared_trial, transport_trial

DELAYS = (1, 2, 4)


def jobs(directory):
    from robot import guard_report, region_report

    source = directory.parent / "exp412"
    rows, audits = (blank_turn_report.indexed(source / f"{name}.tsv") for name in ("returns", "audit"))
    choices = guard_report.read(source / "choices.tsv")
    keys = [(room, key) for room in post_visibility.ROOMS for key in shared_trial.keys()]
    for (room, key), c in zip(keys, choices, strict=True):
        if room != c["room"] or key != region_report.key(c):
            raise ValueError("different search order")
        if key[0] == "view-mid-both":
            tag = (room, *key, "reveal" if c["reveal"] else "spinhold")
            yield directory, room, key, c, rows[tag], audits[tag]


def motions(directory, room, key, delays):
    scene = partial(gate.scene, directory=directory, sample=post_visibility.ROOMS[room])
    return partial(frozen_sweep_trial.motion, leg_trial.controller(directory), key, delays, "spinhold", None,
                   make_scene=scene, seconds=gate.SECONDS)


def walk(job, *, only=None):
    directory, room, key, c, old, audit = job
    leg_trial.controller(directory)
    from robot import blank_turn, blank_turn_audit, early_branch, early_branch_audit as check, early_routes
    from robot import return_body, return_walk, sector_blocks, staged_audit

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=gate.SECONDS)
    motion = motions(directory, room, key, delays)
    scan = blank_turn.Scan(return_walk.SPEEDS, "reveal")
    row, ref = motion(search_move=scan)
    row["arm"] = old["arm"]
    if (blank_turn_trial.strings(dict(room=room, **row)) != old or blank_turn_trial.digest(ref) != audit["digest"]
            or bool(scan.lateral) != bool(c["reveal"])):
        raise ValueError(f"changed original: {room} {key}")
    base = row["arm"]
    departure = int(audit["departure"]) if audit["departure"] else None
    frames = sector_blocks.sequences(directory, key[2], gate.SECONDS)
    evidence = list(check.influence(row, ref, delays, post_visibility.ROOMS[room], gate.SECONDS, frames))
    reports = ref["decision"]
    info = dict(departure=departure, seen=",".join(str(int(k)) for k in reports[reports[:, 1] > 0., 0]),
                last_decision=int(reports[-1, 0]) if len(reports) else 0)
    rows, tracks = {base: blank_turn_trial.strings(row)}, {base: ref}
    forks = {base: (0, None, base)}
    for delay in DELAYS:
        tick = departure + delay * return_body.HZ if departure is not None else None
        ready = check.available(ref, tick, gate.SECONDS)
        info[f"at{delay}"] = int(ready)
        if not ready:
            continue
        for path in early_routes.PATHS:
            if only is not None and (delay, path) not in only:
                continue
            arm = f"{delay}-{path}"
            fork = early_branch.Scan(return_walk.SPEEDS, delay, path)
            r, trace = motion(search_move=fork)
            if (fork.changed is None or (fork.changed + 1) * return_body.HZ != tick
                    or r["bend"] != early_routes.PATHS[path][0] or r["goal"] != row["goal"]):
                raise ValueError(f"wrong decision: {room} {key} {arm}")
            # The generic handoff clock includes legs of the superseded path.
            r["handoff"] = next((int(d[0]) for d, rec in zip(trace["decision"], fork.records, strict=True)
                                 if r["bend"] and d[0] >= tick and rec["leg"][0] > 0), None)
            rows[arm] = blank_turn_trial.strings(dict(r, arm=arm))
            tracks[arm] = trace
            forks[arm] = delay, tick, path

    def compare(rows, tracks, arm, _search_tick):
        if arm == base:
            staged_audit.route(rows[arm], ref)
            return None
        _, tick, path = forks[arm]
        return check.replacement(ref, tracks[arm], path, tick, row["goal"])

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        search = int(c["tick"]) if c["tick"] else None
        side = int(c["reveal"]) if c["reveal"] else None
        checks = list(blank_turn_audit.audit(directory, out, room, rows, tracks, delays, search,
                                            dict.fromkeys(rows, side), compare=compare))
    results = []
    for a in checks:
        arm = a["arm"]
        delay, tick, path = forks[arm]
        if str(a["departure"] or "") != audit["departure"]:
            raise ValueError("changed departure")
        trace = tracks[arm]
        first = np.flatnonzero(trace["touch"])
        if len(first) and first[0] != round(500 * float(rows[arm]["first_s"])):
            raise ValueError("first force mismatch")
        results.append(dict(room=room, **rows[arm], delay=delay, fork_tick=tick, path=path,
                            change_tick=a["change_tick"], walking_ms=a["walking_ms"], lowering_ms=a["lowering_ms"],
                            digest=blank_turn_trial.digest(trace)))
    return info, evidence, results, tracks


def run(job, *, parts):
    _, room, (condition, layout, seed), _, _, old = job
    name = parts / f"{room}-{layout}-{seed}.json"
    if not name.exists():
        info, evidence, results, _ = walk(job)
        identity = dict(room=room, condition=condition, layout=layout, seed=seed)
        data = (dict(identity, **info), [dict(identity, **r) for r in evidence], results)
        tmp = name.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, default=lambda x: x.item()))
        tmp.replace(name)
    data = json.loads(name.read_text())
    if data[2][0]["digest"] != old["digest"]:
        raise ValueError(f"stale source: {name}")
    return data


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import flank_audit
    from robot.mat_replay import write

    work = list(jobs(directory))
    flank_audit.donors(directory, directory.parent / "exp412", False)
    parts = out / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    starts, events, returns = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for info, evidence, results in pool.map(partial(run, parts=parts), work):
            starts.append(info)
            events.extend(evidence)
            returns.extend(results)
            if len(starts) % 16 == 0 or len(starts) == len(work):
                print(len(starts), "starts,", len(returns), "walks checked", flush=True)
    write(out / "starts.tsv", starts)
    write(out / "events.tsv", events)
    write(out / "returns.tsv", returns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp412")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
