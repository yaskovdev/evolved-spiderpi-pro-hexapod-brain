"""Exp320. Score both forecasts even when the robot chose the other bend."""
import argparse
from pathlib import Path

import numpy as np

from robot import bend_report, forecast_trial, guard_report, leg_report, region_report, return_body, settle_trial
from robot import route_forecast as f
from robot.mat_replay import write
from spider import landing

SELECTORS = ("simple", *f.METHODS)
ARMS = (*forecast_trial.CONTROLS, *SELECTORS)


def forecasts(groups, rows):
    index = {(*region_report.key(r), r["arm"], r["option"]): r for r in rows}
    expected = {(*key, method, option) for key, group in groups.items() if float(group["region"]["bend"] or 0.)
                for method in f.METHODS for option in f.FIXED}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError("missing or duplicate forecast")
    scored = []
    for key, group in groups.items():
        bend = float(group["region"]["bend"] or 0.)
        if group["still"]["touch"] != "0" or group["still"]["hit"] != "0":
            raise ValueError(f"bad standing control: {key}")
        for method in SELECTORS:
            if method == "simple" or not bend:
                reduce = abs(bend) >= .24
            else:
                scores = []
                for option in f.FIXED:
                    forecast = index[(*key, method, option)]
                    p = np.array([float(forecast[m]) for m in region_report.METRICS])
                    t, h, c = p
                    if not (0. <= t <= 1. and 0. <= c <= h <= 1. and h - c <= t + 1e-12 and c + t <= 1. + 1e-12):
                        raise ValueError("inconsistent joint event")
                    scores.append(p)
                    actual = group[option]
                    for metric, prob in zip(region_report.METRICS, p, strict=True):
                        observed = int(actual[metric])
                        scored.append(dict(condition=key[0], layout=key[1], seed=key[2], arm=method, option=option,
                                           metric=metric, predicted=prob, observed=observed, error=(prob - observed)**2))
                reduce = f.narrow(np.asarray(scores))
            selected = "half" if reduce else "region"
            row = group[method]
            if row["selected"] != selected:
                raise ValueError(f"{method} did not use its forecast: {key}")
            for field in ("goal", "bend", "touch", "contact_s", "obstacle", "hit", "clean", "stop", "seconds"):
                if row[field] != group[selected][field]:
                    raise ValueError(f"{method} does not match {selected}: {key} {field}")
    return scored


def errors(scored):
    for layout in (*return_body.TRANSFER, "new"):
        layouts = return_body.TRANSFER if layout == "new" else (layout,)
        fresh = [r for r in scored if r["condition"] == "ordinary" and r["layout"] in layouts]
        for method in f.METHODS:
            for metric in region_report.METRICS:
                batch = [r for r in fresh if r["arm"] == method and r["metric"] == metric]
                if batch:
                    yield dict(layout=layout, arm=method, metric=metric, n=len(batch),
                               **{k: np.mean([r[k] for r in batch]) for k in ("predicted", "observed", "error")})


def misses(groups, out):
    """Diagnostic only: final pose against the original disc does not predict a fixed-disc walk."""
    for (condition, layout, seed), group in groups.items():
        if condition != "ordinary" or layout not in return_body.TRANSFER:
            continue
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            for arm in ("region", "half", "history"):
                r = group[arm]
                if r["stop"] != "rest" or int(r["touch"]) or int(r["hit"]):
                    continue
                q = z[arm + "_q"]
                end = len(z[arm + "_action"])
                delta = z[arm + "_initial"] - q[-1, :2]
                initial = landing.overlap(settle_trial.rotate(delta, -settle_trial.heading(q[-1])))
                shift = np.linalg.norm(q[:, 25:27], axis=1)
                moved = np.flatnonzero(shift > .01)
                yield dict(layout=layout, seed=seed, arm=arm, walk=r["walk"], goal=r["goal"], bend=r["bend"],
                           first_cm_s=moved[0] / return_body.HZ if len(moved) else None, rest_s=r["seconds"],
                           rest_shift_cm=shift[end] * 100, final_shift_cm=r["mat_cm"],
                           lowering_cm=100 * np.linalg.norm(q[-1, 25:27] - q[end, 25:27]),
                           original_overlap_cm=initial * 100, final_overlap_cm=r["overlap_cm"])


def report(out, prior, audit):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, forecast_trial.batches, ARMS)
    bend_report.check([r for r in rows if r["layout"] in ("clear", "patch")], prior, forecast_trial.CONTROLS)
    scored = forecasts(groups, guard_report.read(out / "predictions.tsv"))
    if audit:
        leg_report.audit(rows, out)
        write(out / "misses.tsv", list(misses(groups, out)))
    sets = {(c, k): [v for key, v in groups.items() if key[:2] == (c, k)]
            for c, k, _, _ in forecast_trial.batches()}
    sets["ordinary", "new"] = [g for k in return_body.TRANSFER for g in sets["ordinary", k]]
    sets["stress", "all"] = [g for (c, _), batch in sets.items() if c in ("silent", "blind") for g in batch]
    summary, pairs = bend_report.summarize(sets, ARMS)
    for r in summary:
        batch = sets[r["condition"], r["layout"]]
        r["bends"] = sum(float(g["region"]["bend"] or 0.) != 0. for g in batch)
        r["narrowed"] = r["bends"] if r["arm"] == "half" else sum(g[r["arm"]]["selected"] == "half" for g in batch)
        if r["layout"] in ("new", "all") or r["arm"] in ("history", "region"):
            print(*(r[k] for k in ("condition", "layout", "arm", "touch", "hit", "clean", "narrowed")))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)
    write(out / "errors.tsv", list(errors(scored)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp319 controls")
    parser.add_argument("--audit", action="store_true", help="verify motion, loaded contact and landing histories")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
