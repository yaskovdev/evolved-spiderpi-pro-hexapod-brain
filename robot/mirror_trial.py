"""Exp349. Walk the other side only when the original sounder detour was narrowed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, passage_trial as passage, region_trial, search_trial


def filename(key):
    condition, layout, seed = key
    return f"{condition}-{layout}-{seed}.npz"


def histories(prior, groups):
    from robot import bend_report, return_scan

    for key, g in groups.items():
        if not g["spinhold"]["bend"]:
            continue
        with np.load(prior / filename(key)) as z:
            reports, views = bend_report.history(z["spinhold_action"], z["spinhold_signal"], z["spinhold_decision"])
        yield key, (reports[-return_scan.BLOCK:].copy(), views[-len(return_scan.LOOKS):, 4:11].copy(),
                    views[-1, 11:13].copy())


def replay(history, ref):
    from robot import cause_report, route_menu

    scan, bend = cause_report.replay(*history, route_menu.Scan("residual", None))
    if bend != float(ref["bend"]) or scan.goal != int(ref["goal"]):
        raise ValueError("changed SpinHold detour")
    return scan.reduced


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import centre_error, mirror_route, return_walk, slide_body, view_persistence

    condition, layout, seed = key
    room = passage.scene(seed, condition, layout)
    room.mat_camera = view_persistence.Detector(seed, condition.split("-")[0])
    room.mat_report = centre_error.Report(room, None, model="nearby")
    scan = mirror_route.Approach(return_walk.SPEEDS, "mirror")
    body = slide_body.Body(room, region_trial.SECONDS)
    row, track = return_walk.run(make, room, str(seed), "spinhold", region_trial.SECONDS, scan=scan, body=body)
    if scan.gaps is None:
        raise ValueError("no sonar branch")
    body.record(row, track)
    handoff = next((int(d[0]) for d, r in zip(track["decision"], scan.records, strict=True)
                    if r["leg"][0] > 0), None)
    row.update(arm="mirror", condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
               masked="".join(map(str, room.missed_posts[0].astype(int))), handoff=handoff,
               **search_trial.events(track, scan.trigger))
    track.update(detection=np.asarray(room.mat_camera.log).reshape(-1, 9),
                 error=np.asarray(room.mat_report.log).reshape(-1, 2), views=np.asarray(scan.views).reshape(-1, 10),
                 gaps=scan.gaps, wide=scan.wide)
    np.savez_compressed(out / filename(key), **{f"mirror_{k}": v for k, v in track.items()})
    return row


def main(directory, prior, out, workers):
    leg_trial.controller(directory)
    from robot import staged_report
    from robot.mat_replay import write

    groups = staged_report.index(prior, schedule=passage.batches, draw=passage.draw)
    out.mkdir(parents=True, exist_ok=True)
    scans = dict(histories(prior, groups))
    samples, walls, targets = zip(*scans.values(), strict=True)
    np.savez_compressed(out / "scans.npz", keys=list(scans), samples=samples, walls=walls, targets=targets)
    jobs = [(directory, out, k) for k, h in scans.items() if replay(h, groups[k]["spinhold"])]
    print(len(scans), "departures,", len(jobs), "reflections", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for n, row in enumerate(pool.map(run, jobs), 1):
            rows.append(row)
            if n % 128 == 0 or n == len(jobs):
                write(out / "returns.tsv", rows)
                print(n, "walks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp346")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.out, args.workers)
