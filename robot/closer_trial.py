"""Exp354. Run the four continuations only on the original zero-bend departures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, mirror_trial, omit_trial, region_trial, search_trial, transport_trial


def controls(prior, weak):
    from robot import staged_report, weak_report

    groups = weak_report.index(prior, weak)
    sets = staged_report.collect(groups, weak)
    selected = {k: g for k, g in groups.items() if k[0].split("-")[-1] in omit_trial.MODES}
    straight = [k for k, g in selected.items() if g["spinhold"]["bend"] and float(g["spinhold"]["bend"]) == 0.]
    return selected, {k: b for k, b in sets.items() if k[0].split("-")[-1] in omit_trial.MODES}, straight


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import centre_error, closer_route, return_body, return_walk, view_persistence, weak_post

    condition, layout, seed = key
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid")
    rows, tracks = [], {}
    for rule in closer_route.RULES:
        room = transport_trial.scene(seed, condition, layout, delays=delays)
        room.mat_camera = view_persistence.Detector(seed, "view")
        room.mat_report = centre_error.Report(room, None, model="nearby")
        scan = closer_route.Approach(return_walk.SPEEDS, rule)
        body = weak_post.Body(room, region_trial.SECONDS)
        row, track = return_walk.run(make, room, str(seed), "spinhold", region_trial.SECONDS, scan=scan, body=body)
        body.record(row, track)
        if row["bend"] != 0.:
            raise ValueError("different first route")
        row.update(arm=rule, condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
                   masked="".join(map(str, room.missed_posts[0].astype(int))), handoff=None,
                   departure=return_body.HZ * (scan.departure + 1),
                   interrupt=return_body.HZ * (scan.interrupt + 1) if scan.interrupt is not None else None,
                   new_goal=scan.again.goal if scan.again is not None else None,
                   new_bend=scan.again.offset[0] if scan.again is not None else None,
                   **search_trial.events(track, scan.trigger))
        track.update(detection=np.asarray(room.mat_camera.log).reshape(-1, 9),
                     error=np.asarray(room.mat_report.log).reshape(-1, 2), views=np.asarray(scan.views).reshape(-1, 10))
        rows.append(row)
        tracks.update({f"{rule}_{k}": v for k, v in track.items()})
    np.savez_compressed(out / mirror_trial.filename(key), **tracks)
    return rows


def main(directory, prior, weak, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    groups, _, straight = controls(prior, weak)
    out.mkdir(parents=True, exist_ok=True)
    print(len(groups), "starts,", len(straight), "straight departures", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, batch in enumerate(pool.map(run, ((directory, out, k) for k in straight)), 1):
            rows.extend(batch)
            if i % 64 == 0 or i == len(straight):
                write(out / "returns.tsv", rows)
                print(len(rows), "motions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp348")
    parser.add_argument("weak", type=Path, help="exp351")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.weak, args.out, args.workers)
