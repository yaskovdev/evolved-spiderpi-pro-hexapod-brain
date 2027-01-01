"""Exp444. Continue the same approach after the client has confirmed a target."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, frozen_sweep_trial, leg_trial, mirror_trial, sector_blocks
from robot import transport_trial, view_route_trial as trial

SHORT, LONG = trial.gate.SECONDS, 96
BASES = frozen_sweep_trial.CONTROLS


def allowed(clock, mark_tick):
    from robot import return_body

    if clock not in ("short", "late", "finish"):
        raise ValueError(clock)
    tick = int(mark_tick or 0)
    if not 0 <= tick <= SHORT * return_body.HZ or tick % return_body.HZ:
        raise ValueError("confirmation outside the short decision clock")
    return clock == "finish" and tick > 0 or clock == "late" and tick > SHORT * return_body.HZ // 2


def needed(row):
    return row["stop"] == "still" or row["stop"] == "timeout" and allowed("finish", row["mark_tick"])


def check_choice(old, new):
    # Region and Joint can still be scanning when a late confirmation earns the extension.
    if (old["mark_tick"] != new["mark_tick"] or old["arm"] != new["arm"]
            or old["bend"] is not None and (old["goal"], old["bend"]) != (new["goal"], new["bend"])):
        raise ValueError("changed target or first route")


def requests(case):
    for name in BASES:
        yield name, case[name]
    schedule = case["retry"]["schedule"]
    if case["retry"]["departure"]:
        for route, row in case["menus"][schedule].items():
            yield f"{schedule}:{route}", row


def scene(key, *, directory, room, seconds):
    from robot import rank_trial

    arena = rank_trial.scene(key, sample=partial(trial.draw, room))
    arena.hidden = np.repeat(arena.hidden[:1], seconds, axis=0)
    arena.ghost = np.repeat(arena.ghost[:1], seconds, axis=0)
    sector_blocks.inject(arena, key[1].split("-")[1], sector_blocks.sequences(directory, key[2], seconds))
    return arena


def motion(directory, room, key, request, seconds):
    make = leg_trial.controller(directory)
    from robot import return_walk, view_route

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=seconds)
    arena = partial(scene, directory=directory, room=room, seconds=seconds)
    scan = None
    if request in BASES:
        arm = request
    else:
        schedule, route = request.split(":")
        arm = "spinhold"
        scan = view_route.Scan(return_walk.SPEEDS, schedule, route)
    row, trace = frozen_sweep_trial.motion(make, key, delays, arm, None, seconds=seconds, make_scene=arena,
                                          search_move=scan)
    if scan is not None:
        if scan.choice != route:
            raise ValueError("changed approach")
        row["arm"] = route
    return row, trace, delays


def prefix(before, after):
    from robot import region_report

    if before.keys() != after.keys():
        raise ValueError("different fields in extended walk")
    n = len(before["action"])
    # The old lowering is an alternative ending, not part of the next approach.
    ends = dict.fromkeys(("belly", "touch", "height_mm"), n * region_report.STEPS)
    ends["q"] = n + 1
    shared = {}
    for field, values in before.items():
        old = values[:ends.get(field)]
        np.testing.assert_array_equal(old, after[field][:len(old)], err_msg=field)
        shared[field] = old
    return blank_turn_trial.digest(shared)


def audit(directory, room, key, row, trace, delays):
    from robot import centre_audit, leg_report, passage_audit, sector_audit

    _, layout, seed = key
    frames = sector_blocks.sequences(directory, seed, LONG)
    passage_audit.readings(row, trace, delays=delays, draw=partial(trial.draw, room), seconds=LONG,
                           sectors=lambda x: sector_audit.expected(x, layout.split("-")[1], frames))
    errors = centre_audit.reconstruct(row, trace, model="nearby")
    np.testing.assert_allclose(trace["error"], errors, atol=1e-12, rtol=0.)
    loads = []
    fields = ("q", "action", "decision", "touch", "belly", "initial")
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        np.savez(out / mirror_trial.filename(key), **{f"{row['arm']}_{k}": trace[k] for k in fields})
        leg_report.audit([row], out, contacts=loads)
    return {k: loads[0][k] for k in ("walking_ms", "lowering_ms")}


def extend(directory, room, key, request, digest, mark):
    old, before, _ = motion(directory, room, key, request, SHORT)
    if (blank_turn_trial.digest(before) != digest or old["seconds"] != SHORT
            or old["stop"] not in ("timeout", "still") or str(old["mark_tick"] or "") != mark):
        raise ValueError(f"not the original timeout: {room} {key} {request}")
    row, after, delays = motion(directory, room, key, request, LONG)
    stamp = prefix(before, after)
    check_choice(old, row)
    loads = audit(directory, room, key, row, after, delays)
    return dict(room=room, request=request, original=digest, prefix=stamp, digest=blank_turn_trial.digest(after),
                **row, **loads)


def jobs(directory, starts, seeds):
    for room, key in trial.starts(seeds):
        case = starts[room, key[1], key[2]]
        for name, row in requests(case):
            if needed(row):
                yield directory, room, key, name, row["digest"], row["mark_tick"]


def main(directory, out, seeds, workers, *, shard=None):
    leg_trial.controller(directory)
    from robot import view_route_fixed
    from robot.mat_replay import write

    if shard is None:
        starts = view_route_fixed.collect(directory.parent / "exp429/main")
    else:
        starts = view_route_fixed.collect(shard, seeds, directory=directory, replay=True)
    work = list(jobs(directory, starts, seeds))
    rows = []
    for (_, room, key, request, digest, mark), r in trial.batches(out, work, extend, workers, "extended"):
        if (r["room"], r["layout"], r["seed"], r["request"], r["original"], str(r["mark_tick"] or "")) != (
                room, key[1], key[2], request, digest, mark):
            raise ValueError("stale continuation")
        rows.append(r)
    write(out / "extended.tsv", rows)


if __name__ == "__main__":
    main(*trial.arguments(__doc__, pilot=trial.SEEDS[:2]))
