"""Exp356. Run a frozen selector and both alternatives, sharing rooms but never their truth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import leg_trial, mirror_trial, omit_trial, passage_trial, region_trial, search_trial
from robot import staged_trial, transport_trial, width_pair_trial

FIRST, COUNT = 3560000, 512
CONTROLS = (*width_pair_trial.CONTROLS, "joint", "spinhold")
EXTRA = ("look", "lookplan", "finish")
PILOT = (("both", "ahead-pinch", 5), ("mixed", "ahead-pinch", 49), ("ordinary", "away-flare", 40),
         ("silent", "away-pinch", 5), ("both", "ahead-flare", 22))


def layout(seed, shift):
    i = seed - FIRST
    if not 0 <= i < COUNT:
        raise ValueError(seed)
    heading = staged_trial.FACING[i % 8 // 4]
    shape = "shift" if shift else passage_trial.LAYOUTS[i % 16 // 8]
    return f"{heading}-{shape}"


def keys():
    for seed, shift, mode in product(range(FIRST, FIRST + COUNT), (False, True), omit_trial.MODES):
        yield f"view-mid-{mode}", layout(seed, shift), seed


def draw(seed, name):
    if seed < FIRST:
        return passage_trial.draw(seed, name)
    ordinary = layout(seed, False)
    start, posts, mask, ghost = passage_trial.placement(seed, ordinary)
    if name == layout(seed, True):
        shift = -.18 * np.sign(posts[0][1])
        posts[1::2] = [(x, y + shift) for x, y in posts[1::2]]
    elif name != ordinary:
        raise ValueError((seed, name))
    return start, posts, mask, ghost


def scene(key):
    condition, name, seed = key
    return width_pair_trial.scene(seed, "drag-" + condition.split("-")[-1], name, sample=draw)


def motion(make, key, delays, arm, model, *, make_scene=scene, body_type=None, seconds=region_trial.SECONDS, scan=None,
           buffer=None, dispatch=None, search_move=None, first=None, raw=None, search_limit=None, observe=None):
    from robot import centre_error, closer_route, frozen_sweep, return_body, return_walk, view_persistence, weak_post

    condition, _, seed = key
    room = make_scene(key)
    room.camera_delay = delays
    room.mat_camera = view_persistence.Detector(seed, "view")
    if first is None:
        room.mat_report = centre_error.Report(room, None, model="nearby")
    else:
        from robot import linked_trial

        room.mat_report = linked_trial.linked(room, first, raw=raw, model="nearby")
    body = (body_type or weak_post.Body)(room, seconds)
    parent = "spinhold" if arm in EXTRA else arm
    if observe is not None and (search_move is not None or arm in EXTRA or first is not None):
        raise ValueError("poll observer requires an independent scan from tick zero")
    if search_move is not None:
        if arm != "spinhold" or scan is not None or dispatch is not None or first is not None:
            raise ValueError("a search move requires the original SpinHold clock")
        scan = search_move
        observe = scan.polls.append
    elif arm == "finish":
        scan = frozen_sweep.Finish(return_walk.SPEEDS, model)
        observe = scan.reports.append
    elif arm in EXTRA:
        scan = closer_route.Approach(return_walk.SPEEDS, arm)
    elif scan is None:
        scan = staged_trial.policy(arm, return_walk.SPEEDS)
    if buffer is not None:
        scan.buffer = buffer
    row, track = return_walk.run(make, room, str(seed), parent, seconds, first=first,
                                 scan=scan, body=body, observe=observe, dispatch=dispatch, search_limit=search_limit)
    if "goal" not in row:
        row["goal"] = scan.goal if row["bend"] is not None else None
    body.record(row, track)
    handoff = None
    if row["bend"]:
        handoff = next((int(d[0]) for d, r in zip(track["decision"], scan.records, strict=True)
                        if r["leg"][0] > 0), None)
    trigger = scan.trigger if parent in staged_trial.SEARCH else None
    lateral = getattr(scan, "lateral", None) if search_move is not None or dispatch is not None else None
    row.update(arm=arm, condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
               masked="" if room.missed_posts is None else "".join(map(str, room.missed_posts[0].astype(int))),
               handoff=handoff,
               departure=None, interrupt=None, new_goal=None, new_bend=None, accepted=None,
               **search_trial.events(track, trigger, lateral=lateral, queue=dispatch.log if lateral and dispatch else None))
    track.update(detection=np.asarray(room.mat_camera.log).reshape(-1, 9),
                 error=np.asarray(room.mat_report.log).reshape(-1, 2))
    if parent in staged_trial.SEARCH:
        track["views"] = np.asarray(scan.views).reshape(-1, 10)
    if arm in EXTRA:
        if row["bend"] != 0.:
            raise ValueError("not a straight approach")
        row["departure"] = (scan.departure + 1) * return_body.HZ
        if scan.interrupt is not None:
            row["interrupt"] = (scan.interrupt + 1) * return_body.HZ
        if scan.again is not None:
            row.update(new_goal=scan.again.goal, new_bend=scan.again.offset[0])
        if arm == "finish" and scan.offer is not None:
            row["accepted"] = int(scan.replan)
            track.update(inputs=scan.inputs, change=scan.change)
    return row, track


def run(job, *, make_scene=scene, body_type=None):
    directory, out, path, key = job
    make = leg_trial.controller(directory)
    from robot import frozen_sweep

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    rows, tracks = {}, {}
    for arm in (*CONTROLS, *EXTRA):
        if arm in EXTRA and rows["spinhold"]["bend"] != 0.:
            break
        model = frozen_sweep.load(path) if arm == "finish" else None
        row, track = motion(make, key, delays, arm, model, make_scene=make_scene, body_type=body_type)
        rows[arm], tracks[arm] = row, track
        if arm == "finish":
            selected = "lookplan" if row["accepted"] else "look"
            for field, data in tracks[selected].items():
                np.testing.assert_array_equal(data, track[field], err_msg=f"{key} {selected} {field}")
    np.savez_compressed(out / mirror_trial.filename(key),
                        **{f"{a}_{k}": v for a, trace in tracks.items() for k, v in trace.items()})
    return list(rows.values())


def pilot(directory, out, path, *, execute=run):
    from robot import guard_report, omit_audit, region_report
    from robot.mat_replay import write

    prior, weak, closer = (directory.parent / f"exp{n}" for n in (348, 351, 354))
    old = {(*region_report.key(r), r["arm"]): r for d in (prior, weak, closer)
           for r in guard_report.read(d / "returns.tsv")}
    results = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for mode, name, i in PILOT:
            key = f"view-mid-{mode}", name, passage_trial.FIRST + i
            file = mirror_trial.filename(key)
            write(folder / "returns.tsv", execute((directory, folder, path, key)))
            rows = guard_report.read(folder / "returns.tsv")
            for r in rows:
                a = r["arm"]
                if a == "finish":
                    results.append(r)
                    continue
                ref = old[*key, a]
                if any(r[k] != v for k, v in ref.items()):
                    raise ValueError(f"changed pilot {key} {a}")
                source = closer if a in EXTRA else omit_audit.source(prior, weak, mode)
                with np.load(source / file) as expected, np.load(folder / file) as actual:
                    for k in expected.files:
                        if k.startswith(a + "_"):
                            np.testing.assert_array_equal(actual[k], expected[k], err_msg=f"{key} {k}")
    if len(results) != len(PILOT) or {r["accepted"] for r in results} != {"", "0", "1"}:
        raise ValueError("pilot did not exercise all release cases")
    write(out / "pilot.tsv", results)
    print("Old controls and continuations reproduced. Pilot choices:", [r["accepted"] for r in results])


def main(directory, out, workers, prepare, *, schedule=keys, execute=run):
    leg_trial.controller(directory)
    from robot import frozen_sweep
    from robot.mat_replay import write

    out.mkdir(exist_ok=True, parents=True)
    path = out / "training.npz"
    if prepare:
        train = frozen_sweep.training(directory.parent / "exp354", directory.parent / "exp355")
        np.savez_compressed(path, **train)
        pilot(directory, out, path, execute=execute)
        return
    if not (out / "pilot.tsv").is_file() or not path.is_file():
        raise ValueError("prepare the frozen training bank and verify old controls with --pilot")
    jobs = ((directory, out, path, k) for k in schedule())
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(execute, jobs), 1):
            rows.extend(batch)
            if i % 128 == 0:
                write(out / "returns.tsv", rows)
                print(i, "starts,", len(rows), "motions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347, 348, 351, 354 and 355")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
