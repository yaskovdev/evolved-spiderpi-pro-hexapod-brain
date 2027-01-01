"""Exp430. Walk the five frozen policies and eight controls on fresh complete draws."""
from functools import partial
from hashlib import sha256

from robot import blank_turn_trial, flank_audit, leg_trial, recheck_trial, view_route_trial as prior
from robot import view_route_walk

SEEDS = range(4300000, 4300128)
PILOT = range(4309000, 4309002)
draw = partial(prior.draw, population=SEEDS, pilot=PILOT)


def policies(path):
    from robot import paired_question as policy

    controls = {k: policy.Rule(k, "", None, "gain", "") for k in policy.REACTIVE}
    return {**controls, **policy.read(path)}


def motion(run, rule, predict):
    from robot import paired_question as policy, return_walk

    scan = policy.Scan(return_walk.SPEEDS, rule, predict)
    row, track = run(search_move=scan)
    return row, track, scan


def run(directory, room, key, *, path, sample=draw, load=policies, record=None):
    make = leg_trial.controller(directory)
    from robot import paired_question_replay as replay

    stamp = sha256(path.read_bytes()).hexdigest()
    rules = load(path)
    base, checks = prior.controls(directory, room, key, sample=sample)
    execute, delays = view_route_walk.motion(directory, room, key, sample=sample)
    predict = recheck_trial.models(directory.parent)
    rows, tracks, ticks, sides = {}, {}, {}, {}
    for name, rule in rules.items():
        row, track, scan = motion(execute, rule, predict)
        row = blank_turn_trial.strings(dict(row, arm=name))
        decision = replay.decision(make, row, track, scan, checks, predict)
        if record is not None:
            decision.update(record(scan, checks))
        ticks[name], sides[name] = decision["tick"], decision["side"]
        rows[name], tracks[name] = dict(row, room=room, **decision), track

    tested = []
    audits = view_route_walk.audit(directory, room, key, rows, tracks, delays, ticks, sides, replay.commands,
                                   sample=sample)
    for audit in audits:
        name = audit["arm"]
        row = rows[name]
        if (bool(audit["override"]) != (sides[name] is not None) or audit["departure"] != row["leave"]):
            raise ValueError("different search intervention or departure clock")
        tested.append(dict(row, digest=blank_turn_trial.digest(tracks[name]), **{k: audit[k] for k in
                           ("override", "during", "walking_ms", "lowering_ms")}))
    return stamp, base, checks, tested


def main(directory, out, seeds, workers, *, sample=draw, load=policies, record=None, filename="rules.tsv",
         rooms=prior.ROOMS):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    path = out / filename
    stamp = sha256(path.read_bytes()).hexdigest()
    arms = list(load(path))
    if not (out / "blocks.tsv").exists():
        write(out / "blocks.tsv", list(prior.gate.manifest(directory, False, seeds=seeds)))
    flank_audit.donors(directory, out, False, seeds=seeds)
    jobs = [(directory, room, key) for room, key in prior.starts(seeds, rooms=rooms)]
    controls, offers, rows = [], [], []
    execute = partial(run, path=path, sample=sample, load=load, record=record)
    for (_, room, key), (lock, base, checks, batch) in prior.batches(out, jobs, execute, workers, "motions"):
        if lock != stamp or [r["arm"] for r in batch] != arms:
            raise ValueError("stale rules or missing walks")
        if [r["arm"] for r in base] != list(prior.early_trial.prior.CONTROLS):
            raise ValueError("missing control")
        if any((r["room"], r["condition"], r["layout"], int(r["seed"])) != (room, *key) for r in base + batch):
            raise ValueError("wrong start in checkpoint")
        offers.extend(dict(room=room, condition=key[0], layout=key[1], seed=key[2], **c) for c in checks)
        controls.extend(base)
        rows.extend(batch)
    if stamp != sha256(path.read_bytes()).hexdigest():
        raise ValueError("rules changed during the trial")
    write(out / "controls.tsv", controls)
    if offers:
        write(out / "offers.tsv", offers)
    write(out / "returns.tsv", rows)
    print(len(jobs), "starts,", len(controls) + len(rows), "audited motions", flush=True)


if __name__ == "__main__":
    main(*prior.arguments(__doc__, population=SEEDS, pilot=PILOT))
