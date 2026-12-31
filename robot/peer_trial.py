"""Exp384. Probe before a wide Rank departure, with and without using the second sweep."""
import argparse
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np

from robot import early_trial, flank_trial as prior, leg_trial, mirror_trial, transport_trial

MOTIONS = ("turn", "peer")
ARMS = tuple(f"{motion}-{use}" for motion, use in product(MOTIONS, ("keep", "read")))
CONTROLS = (*early_trial.prior.CONTROLS, "rank")


def reference(directory, pilot):
    return directory.parent / ("exp383-pilot" if pilot else "exp383")


@lru_cache(maxsize=1)
def model(directory):
    from robot import spread_choices

    return spread_choices.models(directory.parent)["rank"]


def eligible(directory, pilot):
    """Schedule from the first delivered observations only. No earlier outcome table required."""
    from robot import early_routes, post_pair_report, rank_routes

    observed = post_pair_report.load(reference(directory, pilot) / "histories.npz")
    predict = model(directory)
    for key in prior.keys(pilot):
        if key in observed:
            plan = rank_routes.replay(observed.pop(key), predict)
            if abs(early_routes.PATHS.get(plan.choice, (plan.original,))[0]) >= .6:
                yield key
    if observed:
        raise ValueError("unexpected initial observation")


def index(directory, out, pilot):
    from robot import flank_audit, leg_report, speed_loop_report

    folder = reference(directory, pilot)
    baseline = prior.index(folder, pilot)
    flank_audit.verify_choices(folder, baseline)
    rows = speed_loop_report.indexed(out / "returns.tsv")
    active = {}
    for key, arms in baseline.items():
        old = prior.selected(arms, "rank")
        if abs(float(old["bend"] or 0.)) < .6:
            continue
        batch = active[key] = {a: rows.pop((*key, a)) for a in ARMS}
        for row in batch.values():
            if row["proposal"] != old["arm"] or row["first_goal"] != old["goal"]:
                raise ValueError(f"different initial plan on {key}")
            if any(row[m] != old[m] for m in ("walk", "heading", "distance", "offset", "ghost", "masked",
                                             "hidden", "mark_tick", "trigger_tick")):
                raise ValueError(f"different start or acquisition on {key}")
            if row["stop"] not in leg_report.STOPS or row["stop"] == "still":
                raise ValueError(f"invalid stop on {key}")
            if bool(row["choice"]) != bool(row["bend"]):
                raise ValueError("incomplete departure")
    if rows:
        raise ValueError("unexpected probe on a narrow plan or missing first departure")
    return baseline, active


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import peer_route, return_body, return_walk

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=prior.SECONDS)
    scene = partial(prior.scene, directory=directory)
    data, rows = {}, []
    for arm in ARMS:
        motion, use = arm.split("-")
        scan = peer_route.Scan(return_walk.SPEEDS, model(directory), step=motion == "peer", read=use == "read")
        row, trace = early_trial.prior.motion(make, key, delays, "spinhold", None, make_scene=scene, scan=scan,
                                             seconds=prior.SECONDS)
        if scan.begin is None:
            raise ValueError(f"no wide proposal on {key}")
        row.update(arm=arm, proposal=scan.proposal, first_goal=scan.first_goal, choice=scan.choice,
                   interrupt=(scan.begin + 1) * return_body.HZ,
                   second=None if row["bend"] is None else row["bend"] * scan.second_fraction)
        rows.append(row)
        data.update({f"{arm}_{k}": v for k, v in trace.items() if k != "height_mm"})
    np.savez_compressed(out / mirror_trial.filename(key), **data)
    return rows


def main(directory, out, workers, pilot, audit):
    leg_trial.controller(directory)
    if audit:
        from robot import peer_audit

        peer_audit.audit(directory, out, workers, pilot)
        return
    schedule = list(eligible(directory, pilot))
    if not schedule:
        raise ValueError("no wide proposal to test")
    out.mkdir(exist_ok=False, parents=True)
    print(len(schedule), "wide proposals from first sweeps", flush=True)
    early_trial.main(directory, out, workers, schedule=lambda: schedule, execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp360 and exp383")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot, args.audit)
