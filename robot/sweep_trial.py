"""Exp305. One clock tick per echo, identical turn with and without its flank readings.

    NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m robot.sweep_trial runs/exp297 runs/exp305
"""
import argparse
import json
from pathlib import Path

import numpy as np

from robot import belief_trial, rest_trial

FIRST = 305000
REGIMES = ("persistent", "measured", "silent")
ARMS = ("stock", "slow", "slow_choice", "face", "centre", "sweep")


def recorded():
    """Diagnostic only. Interleave the five possible phases of the slower decision clock."""
    captures = Path(__file__).parent / "captures"
    walk = json.loads((captures / "camera-20261211/walk_sonar_fb.json").read_text())
    with np.load(captures / "ranges-20261219/turn-room.npz") as data:
        turn = json.loads(str(data["meta"]))
    for name, meta in (("chair", walk), ("turn", turn)):
        for i, (t, _, _, _, echo, command) in enumerate(meta["log"]):
            if echo is not None:
                yield dict(recording=name, time=t, raw_m=echo, turn=command[0], forward=command[1],
                           phase=(i // 5) % 5, tick=i // 25, usable=int(0. < echo < 4.))


def matched(centre, sweep):
    """Only the point set may differ before a route is chosen."""
    belief_trial.paired(centre, sweep)
    for k in ("scan", "bearing"):
        np.testing.assert_array_equal(centre[k], sweep[k])
    for k in ("command", "echo", "target", "yaw", "pos", "walls", "seen", "asleep", "choice"):
        scanning = centre["scan"]
        np.testing.assert_array_equal(centre[k][scanning], sweep[k][scanning], err_msg=k)
    np.testing.assert_array_equal(np.isnan(centre["bend"]), np.isnan(sweep["bend"]))
    same = np.all((centre["bend"] == sweep["bend"]) | np.isnan(centre["bend"]), axis=0)
    np.testing.assert_array_equal(centre["command"][:, same], sweep["command"][:, same])
    np.testing.assert_array_equal(centre["used"] & ~sweep["used"], False)


def outcomes(seeds, layout, errors, move, log, rule):
    from spider import belief_return as trial

    rows = rest_trial.outcomes(seeds, layout, errors, move, log, rule)
    for i, row in enumerate(rows):
        if move not in ("stock", "slow"):
            row["arm"] = move
        row.update(scan_s=0, scan_cost=0., scan_touch=0, first_in_scan=0, echoes=0, route=None, depart=None)
        if "scan" not in log:
            continue
        t = row["seconds"]
        scan = log["scan"][:t, i]
        end = min(t + 1, trial.LIMIT)
        route = np.flatnonzero(np.isfinite(log["bend"][:end, i]))
        contact = row["first_touch"]
        row.update(scan_s=int(scan.sum()), scan_cost=log["cost"][:t, i][scan].sum(),
                   scan_touch=int(log["touch"][:t, i][scan].any()),
                   first_in_scan=int(contact is not None and scan[contact]),
                   echoes=int(log["used"][:end, i].sum()))
        if len(route):
            row.update(route=log["bend"][route[0], i], depart=route[0])
    return rows


def deadlines(rows):
    """The live brain first decides at 1 s, but the trial reports the elapsed whole steps before a rest."""
    for errors in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if r["errors"] == errors and r["arm"] == arm]
            for start in ("all", "short", "long"):
                part = [r for r in group if start in ("all", r["start"])]
                for limit in (24, 25):
                    early = [r for r in part if int(r["seconds"]) + 1 <= limit]
                    yield dict(errors=errors, arm=arm, start=start, deadline=limit, n=len(part), rest=len(early),
                               belly=sum(int(r["belly"]) for r in early), clean=sum(int(r["clean"]) for r in early))


def simulate(make, speeds, out):
    from robot.mat_replay import write
    from spider import belief_return as trial, sonar_route

    rows = []
    for errors in REGIMES:
        for layout in trial.LAYOUTS:
            for first in range(FIRST, FIRST + trial.COUNT, trial.BATCH):
                seeds = range(first, first + trial.BATCH)
                tracks = {}
                for move in ("stock", "slow", *sonar_route.ARMS):
                    policy = sonar_route.Policy(len(seeds), move, speeds) if move in sonar_route.ARMS else None
                    observer = rest_trial.Observer(speeds) if move != "stock" else None
                    _, log = trial.run(make, speeds, seeds, layout, errors, move, policy=policy, rest=observer)
                    if observer is not None:
                        observer.save(log)
                    if policy is not None:
                        policy.save(log)
                    tracks[move] = log
                    if move != "stock":
                        belief_trial.paired(tracks["stock"], log)
                    if move == "sweep":
                        matched(tracks["centre"], log)
                    if move in ("stock", "slow"):
                        rows.extend(outcomes(seeds, layout, errors, move, log, "original"))
                    if observer is not None:
                        rows.extend(outcomes(seeds, layout, errors, move, log, "choice"))
                        if first == FIRST and layout == "post" and errors == "persistent":
                            control = sonar_route.Policy(len(seeds), move, speeds) if policy is not None else None
                            _, executed = trial.run(make, speeds, seeds, layout, errors, move, policy=control,
                                                    rest=rest_trial.Observer(speeds, "choice"))
                            rest_trial.check(rest_trial.stopped(log, "choice"), executed)
                    np.savez_compressed(out / f"{errors}-{layout}-{first}-{move}.npz", **log)
            print(errors, layout, len(rows), "returns scored", flush=True)
    write(out / "returns.tsv", rows)


def scans(rows):
    from spider import belief_return as trial, sonar_route

    for errors in REGIMES:
        for layout in ("all", *trial.LAYOUTS):
            group = [r for r in rows if r["errors"] == errors and layout in ("all", r["layout"])]
            centre = {(r["layout"], r["seed"]): r for r in group if r["arm"] == "centre"}
            for arm in sonar_route.ARMS:
                part = [r for r in group if r["arm"] == arm]
                compare = []
                if arm == "sweep":
                    for r in part:
                        other = centre[r["layout"], r["seed"]]
                        if any(r[k] != other[k] for k in ("scan_s", "scan_cost", "scan_touch", "depart")):
                            raise ValueError("different scans before choosing the route")
                        if r["route"] != other["route"]:
                            compare.append(r)
                        elif any(r[k] != other[k] for k in ("touch", "clean", "belly", "seconds", "net")):
                            raise ValueError("different result without a change of route")
                yield dict(errors=errors, layout=layout, arm=arm, n=len(part),
                           began=sum(int(r["scan_s"]) > 0 for r in part),
                           routes=sum(bool(r["route"]) for r in part),
                           detoured=sum(float(r["route"] or 0) != 0 for r in part),
                           different=len(compare) if arm == "sweep" else None,
                           **{k: np.mean([float(r[k]) for r in part]) for k in ("scan_s", "scan_cost", "echoes")},
                           **{k: sum(int(r[k]) for r in part) for k in ("scan_touch", "first_in_scan")})


def report(out):
    from robot import belief_report, guard_report, mat_replay

    pairs = {base: ["sweep"] for base in ARMS[:-1]}
    pairs["slow_choice"] += ["face", "centre"]
    pairs["face"].append("centre")
    belief_report.report(out, arms=ARMS, regimes=REGIMES, first=FIRST, pairs=pairs, obstacles=True)
    rows = guard_report.read(out / "returns.tsv")
    mat_replay.write(out / "scans.tsv", list(scans(rows)))
    mat_replay.write(out / "deadlines.tsv", list(deadlines(rows)))
    mat_replay.write(out / "recorded.tsv", list(recorded()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        make = belief_trial.stock(args.directory)
        from robot.floor_replay import live_brain

        speeds = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
        args.out.mkdir(parents=True, exist_ok=True)
        simulate(make, speeds, args.out)
    report(args.out)
