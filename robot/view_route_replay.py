"""Exp429. Run held-out commands online without the surveyed offers or the outcome tables."""
from robot import blank_turn_trial, leg_trial, recheck_trial, view_route_fixed as fixed
from robot import view_route_trial as trial, view_route_walk as walk

REFERENCES = ("turn", "reveal", "hold", "retry")


def assignments(path):
    from robot import guard_report

    frozen = {}
    for r, (fold, held, _) in zip(guard_report.read(path), fixed.folds(), strict=True):
        request = r["schedule"], r["route"]
        if (int(r["fold"]) != fold or list(map(int, r["held"].split(","))) != held
                or request not in fixed.candidates()):
            raise ValueError("invalid held-out lock")
        frozen.update(dict.fromkeys(held, request))
    return frozen


def replay(directory, room, key, policy, request):
    run, _ = walk.motion(directory, room, key)
    from robot import recheck_search, return_walk, search_menu, view_route

    predict = recheck_trial.models(directory.parent)
    if policy in recheck_search.SEARCHES:
        scan = recheck_search.Scan(return_walk.SPEEDS, policy, predict)
    elif policy == "turn":
        scan = search_menu.Scan(return_walk.SPEEDS, "turn", predict)
    elif policy == "constant":
        scan = view_route.Scan(return_walk.SPEEDS, *request, predict, constant=True)
    else:
        schedule, route = policy.split(":")
        scan = view_route.Scan(return_walk.SPEEDS, schedule, route)
    row, track = run(search_move=scan)
    actual = "turn"
    if scan.side is not None:
        name = next(s for s, v in search_menu.SIDES.items() if v == scan.side)
        actual = name + str(len(scan.checks) - 1)
    if policy not in (*REFERENCES, "constant") and (actual, scan.choice) != (schedule, route):
        raise ValueError("unavailable hindsight action")
    result = dict(room=room, layout=key[1], seed=key[2], policy=policy, schedule=actual, path=scan.choice,
                  digest=blank_turn_trial.digest(track))
    return result, row, track


def execute(*job):
    return replay(*job)[0]


def jobs(directory, seeds, frozen):
    replay_seeds = {held[0] for _, held, _ in fixed.folds()}
    for room, key in trial.starts(seeds):
        yield directory, room, key, "constant", frozen[key[2]]
        if key[2] in replay_seeds:
            for name in REFERENCES:
                yield directory, room, key, name, None


def verify(starts, records, *, seeds=None):
    if seeds is None:
        seeds = trial.SEEDS
    expected = {(room, key[1], key[2], name) for _, room, key, name, _ in
                jobs(None, seeds, dict.fromkeys(seeds))}
    for r in records:
        tag = r["room"], r["layout"], int(r["seed"])
        if (*tag, r["policy"]) not in expected:
            raise ValueError("unexpected or duplicate online replay")
        expected.remove((*tag, r["policy"]))
        ref = starts[tag][r["policy"]]
        if ((ref["arm"] if ref["bend"] else "") != r["path"] or ref["schedule"] != r["schedule"]
                or ref["digest"] != r["digest"]):
            raise ValueError(f"online motion differs: {tag} {r['policy']}")
    if expected:
        raise ValueError("missing online replay")


def merge(starts, out, shards):
    from robot import guard_report
    from robot.mat_replay import write

    lock = (out / "fixed.tsv").read_bytes()
    records = []
    for shard in shards:
        if (shard / "fixed.tsv").read_bytes() != lock:
            raise ValueError("changed lock on replay shard")
        seeds = {int(r["seed"]) for r in guard_report.read(shard / "controls.tsv")}
        batch = guard_report.read(shard / "online.tsv")
        verify(starts, batch, seeds=seeds)
        records.extend(batch)
    verify(starts, records)
    write(out / "online.tsv", sorted(records, key=lambda r: int(r["seed"])))


def main(directory, out, seeds, workers):
    if seeds == trial.PILOT:
        raise ValueError("only held-out draws have frozen choices")
    leg_trial.controller(directory)
    from robot.mat_replay import write

    frozen = assignments(out / "fixed.tsv")
    work = list(jobs(directory, seeds, frozen))
    records = [row for _, row in trial.batches(out, work, execute, workers, "online")]
    write(out / "online.tsv", records)


if __name__ == "__main__":
    main(*trial.arguments(__doc__))
