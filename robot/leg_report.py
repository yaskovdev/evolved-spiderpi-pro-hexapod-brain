"""Exp308. Compare corresponding starts, including stops that were not requests to lie down."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import echo_clock, guard_report, leg_trial, return_body, return_scan, settle_trial
from robot.mat_replay import write
from spider import landing, sonar_route, world2d

COUNTS = ("confirmed", "touch", "first_scan", "first_lower", "projected", "hit", "clean")
STOPS = ("rest", "near", "decline", "timeout", "fall", "still")


def departure(z):
    tick = np.flatnonzero(z["sweep_action"][:, 3])[-1] + 1
    end = tick // echo_clock.EVERY + 1
    samples = z["sweep_signal"][end - return_scan.BLOCK:end, :4]
    x, y, yaw, _ = samples[-1]
    decisions = z["sweep_decision"]
    tx, ty = decisions[decisions[:, 0] == tick][0, 11:13]
    distance = math.hypot(tx, ty)
    sites = sonar_route.arcs(samples, x, y, yaw + math.atan2(ty, tx))
    return distance, sites


def endpoint(row, z):
    """Post hoc: how much intrusion is unavoidable at the common endpoint, even before choosing a bend?"""
    distance, sites = departure(z)
    bend = sonar_route.route(distance, sites)
    assert bend == float(row["bend"])
    points = sites[:, :2]
    initial = np.minimum(np.linalg.norm(points, axis=1), world2d.RADIUS)
    terminal = (initial - np.linalg.norm(points - [distance, 0.], axis=1)).max(initial=0.)
    chosen = echo_clock.intrusion(points, bend, distance)
    best = float(row["intrusion_cm"])
    assert terminal * 100 <= best + 1e-8 and best <= chosen * 100 + 1e-8
    return dict(condition=row["condition"], layout=row["layout"], seed=row["seed"], gap=row["gap"],
                bend=bend, best_cm=best, chosen_cm=100 * chosen, endpoint_cm=100 * terminal,
                obstacle=row["obstacle"], touch=row["touch"], hit=row["hit"], clean=row["clean"])


def belly_contacts(row, belly, end):
    """Keep even a single 2 ms load separate from a sustained, requested landing."""
    return dict(condition=row["condition"], layout=row["layout"], seed=row["seed"], arm=row["arm"],
                walking_ms=2 * np.count_nonzero(belly[:end]), lowering_ms=2 * np.count_nonzero(belly[end:]))


def audit(rows, out, *, contacts=None):
    """Rescore the gait histories and 500 Hz contact samples without invoking a controller."""
    endpoints = []
    for condition, layout in sorted({(r["condition"], r["layout"]) for r in rows}):
        for seed in sorted({r["seed"] for r in rows if (r["condition"], r["layout"]) == (condition, layout)}):
            group = [r for r in rows if (r["condition"], r["layout"], r["seed"]) == (condition, layout, seed)]
            with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
                for r in group:
                    arm = r["arm"]
                    q, acts, decisions, hits, belly = (z[f"{arm}_{k}"] for k in
                                                       ("q", "action", "decision", "touch", "belly"))
                    n = len(acts)
                    assert len(q) == n + 1 + return_body.SETTLE * return_body.HZ
                    assert len(hits) == len(belly) == (len(q) - 1) * 20
                    if contacts is not None:
                        contacts.append(belly_contacts(r, belly, n * 20))
                    rest = bool(len(decisions) and decisions[-1, -1])
                    loaded = np.count_nonzero(belly[-250:]) / 250
                    assert loaded == float(r["loaded"])
                    hit = rest and loaded >= .5
                    assert rest == (r["stop"] == "rest")
                    assert int(r["hit"]) == hit and int(r["clean"]) == (hit and not hits.any())
                    assert int(r["touch"]) == hits.any() == bool(r["obstacle"])
                    assert np.isclose(np.count_nonzero(hits) / 500, float(r["contact_s"]))
                    assert np.isclose(n / return_body.HZ, float(r["seconds"]))
                    assert int(r["first_lower"]) == (hits.any() and not hits[:20 * n].any())
                    assert int(r["first_scan"]) == (hits[:20 * n].any() and
                                                    acts[np.flatnonzero(hits)[0] // 20, 3])
                    if "probe_tick" in r:
                        probe = z[f"{arm}_probe"]
                        assert len(probe) == n and probe.sum() == round(float(r["probe_s"]) * return_body.HZ)
                        assert int(r["first_probe"]) == (hits[:20 * n].any() and
                                                         probe[np.flatnonzero(hits)[0] // 20])
                        assert not (probe & acts[:, 3].astype(bool)).any() and not acts[probe, 1:3].any()
                    shift = np.zeros(2) if condition == "fixed" else q[-1, 25:27]
                    assert np.isclose(100 * np.linalg.norm(shift), float(r["mat_cm"]))
                    delta = z[f"{arm}_initial"] + shift - q[-1, :2]
                    reach = 100 * landing.overlap(settle_trial.rotate(delta, -settle_trial.heading(q[-1])))
                    assert np.isclose(reach, float(r["overlap_cm"]))
                    assert int(r["projected"]) == (rest and reach >= 0.)
                    if arm in ("sweep", "centre", "decline") and r["bend"]:
                        assert float(r["gap"]) >= 0. and 0 <= int(r["used"]) <= 25
                        if arm == "sweep":
                            endpoints.append(endpoint(r, z))
                        if arm == "decline" and not rest:
                            veto = float(r["gap"]) > 16. or float(r["intrusion_cm"]) > 2.
                            assert veto == (r["stop"] == "decline")
    if endpoints:
        write(out / "endpoints.tsv", endpoints)


def totals(rows):
    return dict(n=len(rows), **{k: sum(int(r[k]) for r in rows) for k in COUNTS},
                **{k: sum(r["stop"] == k for r in rows) for k in STOPS},
                **{k: np.mean([float(r[k]) for r in rows]) for k in ("seconds", "contact_s", "mat_cm")},
                routed=sum(bool(r["bend"]) for r in rows),
                detoured=sum(float(r["bend"] or 0) != 0. for r in rows))


def report(out, verify):
    rows = guard_report.read(out / "returns.tsv")
    expected = {(condition, layout, str(return_body.FIRST + i), arm)
                for condition, layout in leg_trial.groups() for i in range(12 * len(return_body.OFFSETS))
                for arm in leg_trial.arms(condition)}
    index = {(r["condition"], r["layout"], r["seed"], r["arm"]): r for r in rows}
    if len(index) != len(rows) or index.keys() != expected or any(r["stop"] not in STOPS for r in rows):
        raise ValueError("incomplete or duplicated approach table")
    if verify:
        audit(rows, out)
    summary, pairs = [], []
    for condition in leg_trial.CONDITIONS:
        for name in ("all", "furniture", *leg_trial.LAYOUTS):
            layouts = [k for c, k in leg_trial.groups() if c == condition and
                       (name in ("all", k) or (name == "furniture" and k != "clear"))]
            if not layouts or (name == "furniture" and condition == "silent"):
                continue
            by_arm = {}
            for arm in leg_trial.arms(condition):
                group = [r for r in rows if r["condition"] == condition and r["layout"] in layouts and r["arm"] == arm]
                by_arm[arm] = {(r["layout"], r["seed"]): r for r in group}
                row = dict(condition=condition, layout=name, arm=arm, **totals(group))
                summary.append(row)
                if name == "all":
                    print(condition, arm, *(f"{k}={row[k]}" for k in ("n", "touch", "hit", "clean", "decline")))
            for arm, base in (("sweep", "stock"), ("sweep", "slow"), ("sweep", "centre"), ("decline", "sweep")):
                if base not in by_arm or arm not in by_arm:
                    continue
                paired = [(row, by_arm[base][key]) for key, row in by_arm[arm].items()]
                for metric in ("touch", "hit", "clean"):
                    wins = sum(int(a[metric]) > int(b[metric]) for a, b in paired)
                    losses = sum(int(a[metric]) < int(b[metric]) for a, b in paired)
                    pairs.append(dict(condition=condition, layout=name, arm=arm, base=base, metric=metric,
                                      n=len(paired), added=wins, removed=losses,
                                      points=100 * (wins - losses) / len(paired)))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="check every score against the saved traces")
    args = parser.parse_args()
    report(args.out, args.audit)
