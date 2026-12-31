"""Exp353. Omit one post from range reports only, not from contacts or occlusion of the target."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_trial, passage_trial as passage, region_trial, search_trial, staged_trial, transport_trial

MODES = ("ordinary", "both", "mixed", "silent")
SEARCHES = ("spinhold", "joint")
POSTS = range(4)
ARMS = {f"{arm}{i}": (arm, i) for arm, i in product(SEARCHES, POSTS)}


def batches():
    for mode, facing, layout in product(MODES, staged_trial.FACING, passage.LAYOUTS):
        yield "view-mid-" + mode, f"{facing}-{layout}", passage.FIRST, passage.COUNT


def omit(room, body, i):
    room.missed_posts[0, i] = True
    # mj_ray uses geom_group. Contact filtering is by contype and conaffinity, not rendering group.
    body.m.geom_group[body.m.geom(f"arena_leg{i}").id] = 3


def run(job):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import centre_error, return_walk, view_persistence, weak_post

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid")
    rows, tracks = [], {}
    for arm, (parent, i) in ARMS.items():
        room = transport_trial.scene(seed, condition, layout, delays=delays)
        room.mat_camera = view_persistence.Detector(seed, "view")
        room.mat_report = centre_error.Report(room, None, model="nearby")
        scan = staged_trial.policy(parent, return_walk.SPEEDS)
        body = weak_post.Body(room, region_trial.SECONDS)
        omit(room, body, i)
        row, trace = return_walk.run(make, room, start["walk"], parent, region_trial.SECONDS, scan=scan, body=body)
        body.record(row, trace)
        handoff = None
        if row["bend"]:
            handoff = next((int(d[0]) for d, r in zip(trace["decision"], scan.records, strict=True)
                            if r["leg"][0] > 0), None)
        row.update(arm=arm, parent=parent, omit=i, condition=condition, heading=room.initial[0], handoff=handoff,
                   distance=np.linalg.norm(room.initial_disc), **search_trial.events(trace, scan.trigger),
                   masked="".join(map(str, room.missed_posts[0].astype(int))))
        trace.update(detection=np.asarray(room.mat_camera.log).reshape(-1, 9),
                     error=np.asarray(room.mat_report.log).reshape(-1, 2), views=np.asarray(scan.views).reshape(-1, 10))
        if row["moved_before"]:
            raise ValueError("translation before the first mark")
        rows.append(row)
        tracks.update({f"{arm}_{k}": v for k, v in trace.items()})
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz", **tracks)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
