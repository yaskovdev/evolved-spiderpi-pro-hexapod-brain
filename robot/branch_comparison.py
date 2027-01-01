"""Exp426 and exp441. Compare frozen choices and their forecasts at a common moving fork."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import blank_turn_trial, branch_learning as study, early_branch_report as prior, early_branch_trial as trial
from robot import flank_report, leg_trial, transport_trial

CONTROLS = (*prior.BASES, "gain2")
METRICS = prior.METRICS
HISTORY_PAIRS = (("state", "motion"), ("orders", "goal"), ("motion", "goal"), ("state", "orders"),
                 ("update", "track"), ("sent", "view"), ("track", "view"), ("update", "sent"))


def errors(group, scores):
    truth = study.targets(group)
    if scores.shape[1:] != truth.shape or not np.isin(truth, (0, 1)).all():
        raise ValueError("incomplete forecasts or invalid outcomes")
    # Contact and clear are complementary, so their squared errors coincide.
    return ((scores - truth) ** 2).mean(axis=1)[:, [0, 2]]


def collect(directory, choices, predictions, *, methods=None):
    from robot import branch_readings as b, rank_routes

    if methods is None:
        methods = b.METHODS
    root = directory.parent
    sets, windows, _ = prior.collect(directory, root / "exp425")
    flags = prior.index(r for r in windows if r["delay"] == b.DELAY)
    menus = dict(study.menus(root))
    assignment = study.folds()
    records = []
    for (mode, room), batch in sets.items():
        for g in batch:
            key = prior.identity(g["choice"])
            group = menus.pop(key)
            flag = flags.pop(key)
            available = len(group) > 1
            if (available != bool(flag["reached"]) or available != (key in choices)
                    or available != (key in predictions) or not prior.agree(group[0], g["reveal"])):
                raise ValueError(f"changed eligibility or reference: {key}")
            loss = errors(group, predictions[key]) if available else None
            info = dict(condition=mode, room=room, layout=key[1], seed=key[2], fold=assignment[key[2]],
                        step=int(bool(g["choice"]["reveal"])), available=int(available),
                        **{k: flag[k] for k in ("strike", "before", "fresh", "rescued", "joint", "joint_new")})
            g["fork"] = info
            for j, m in enumerate(methods):
                name = choices[key][m] if available else "spinhold"
                i = rank_routes.MENU.index(name)
                r = g[m] = group[i]
                if i and r["path"] != name:
                    raise ValueError("different physical continuation")
                records.append(dict(info, method=m, action=i, arm=r["arm"], change_tick=r["change_tick"],
                                    contact_error=loss[j, 0] if available else None,
                                    clean_error=loss[j, 1] if available else None,
                                    **{k: r[k] for k in (*METRICS, "stop", "obstacle", "part", "first_s")}))
    if menus or flags or len(choices) != sum(r["available"] for r in records if r["method"] == methods[0]):
        raise ValueError("unpaired start or decision")
    return sets, records


def brier_samples(records, methods):
    groups = defaultdict(list)
    for r in records:
        groups[r["condition"], r["room"]].append(r)
    rng = np.random.default_rng(426)
    seeds = sorted(study.flank_trial.SEEDS)
    index = {s: i for i, s in enumerate(seeds)}
    weights = rng.multinomial(len(index), np.full(len(index), 1 / len(index)), 10000)
    for (condition, room), batch in groups.items():
        counts = np.zeros(len(index))
        sums = np.zeros((len(index), len(methods), 2))
        for r in batch:
            if not r["available"]:
                continue
            i, j = index[r["seed"]], methods.index(r["method"])
            counts[i] += j == 0
            sums[i, j] += r["contact_error"], r["clean_error"]
        values = sums.sum(axis=0) / counts.sum()
        repeated = (weights @ sums.reshape(len(counts), -1)).reshape(-1, *values.shape)
        repeated /= (weights @ counts)[:, None, None]
        yield condition, room, int(counts.sum()), values, repeated


def briers(records):
    from robot import branch_readings as b

    update = b.METHODS.index("update")
    for condition, room, n, values, repeated in brier_samples(records, b.METHODS):
        for j, m in enumerate(b.METHODS):
            limits = np.percentile(repeated[:, update] - repeated[:, j], [2.5, 97.5], axis=0)
            for k, metric in enumerate(("contact", "clean")):
                yield dict(condition=condition, room=room, n=n, method=m, metric=metric,
                           brier=values[j, k], update_minus=values[update, k] - values[j, k],
                           low=limits[0, k], high=limits[1, k])


def history_briers(records, methods):
    for condition, room, n, values, repeated in brier_samples(records, methods):
        for arm, base in HISTORY_PAIRS:
            i, j = methods.index(arm), methods.index(base)
            limits = np.percentile(repeated[:, i] - repeated[:, j], [2.5, 97.5], axis=0)
            for k, metric in enumerate(("contact", "clean")):
                yield dict(condition=condition, room=room, n=n, arm=arm, base=base, metric=metric,
                           arm_brier=values[i, k], base_brier=values[j, k], net=values[i, k] - values[j, k],
                           low=limits[0, k], high=limits[1, k])


def different_motion(a, b):
    if a["digest"] == b["digest"]:
        return False
    # Both change ticks are measured against the same original. A tie needs physical evidence.
    if a["change_tick"] != b["change_tick"]:
        return True
    physical = ("seconds", "overlap_cm", "mat_cm", "bottom_mm", "lift_mm", "walking_ms", "lowering_ms", "contact_s")
    if any(float(a[k]) != float(b[k]) for k in physical):
        return True
    raise ValueError("different traces without a physical witness, replay this pair")


def changes(sets, bases, *, arm="update", history=False):
    for (condition, room), batch in sets.items():
        groups = dict(all=batch)
        if not history:
            for flag in ("fresh", "joint", "joint_new"):
                groups[flag] = [g for g in batch if g["fork"][flag]]
            groups["strike_without_fresh"] = [g for g in batch if g["fork"]["strike"] and not g["fork"]["fresh"]]
            groups["clear"] = [g for g in batch if not g["fork"]["strike"]]
        for label, cases in groups.items():
            for base in bases:
                pairs = [(g[base], g[arm]) for g in cases]
                result = {}
                if history:
                    result.update(arm=arm, choices=sum(a["arm"] != b["arm"] for a, b in pairs),
                                  motions=sum(different_motion(a, b) for a, b in pairs))
                for metric in METRICS:
                    deltas = [float(y[metric]) - float(x[metric]) for x, y in pairs]
                    result[f"added_{metric}"] = sum(d for d in deltas if d > 0.)
                    result[f"lost_{metric}"] = -sum(d for d in deltas if d < 0.)
                for a, c in (("touch", "clean"), ("clean", "touch"), ("touch", "touch")):
                    affected = [(x, y) for x, y in pairs if int(x[a]) and int(y[c])]
                    result[f"{a}_to_{c}"] = len(affected)
                    result[f"{a}_to_{c}_seconds"] = sum(float(y["contact_s"]) - float(x["contact_s"])
                                                        for x, y in affected)
                yield dict(condition=condition, room=room, subset=label, n=len(cases), base=base, **result)


def eights(sets, arms):
    grouped = defaultdict(dict)
    for (_, room), batch in sets.items():
        for g in batch:
            k = prior.identity(g["choice"])
            if k[0] != room or k[:2] in grouped[k[2]]:
                raise ValueError("duplicate variation or wrong room")
            grouped[k[2]][k[:2]] = g
    if len(grouped) != 128 or any(len(g) != 8 for g in grouped.values()):
        raise ValueError("incomplete draw")
    return {("both", "all"): [{m: dict(seed=seed, eight_clean=int(all(int(g[m]["clean"]) for g in cases.values())))
                              for m in arms} for seed, cases in grouped.items()]}


def repeat_keys(sets, method="update", base="state", *, history=False):
    used = set()
    for (_, room), batch in sets.items():
        for side in ("left", "right"):
            eligible = [g for g in batch if g["choice"]["layout"].startswith(side)
                        and g[method]["change_tick"] and int(g["choice"]["seed"]) not in used
                        and (not history or different_motion(g[base], g[method]))]
            chosen = min(eligible, key=lambda g: (g[base]["arm"] == g[method]["arm"], int(g["choice"]["seed"])))
            key = prior.identity(chosen["choice"])
            used.add(key[2])
            yield key, chosen[method]


def exercise(directory, out, sets, observations, predictions, *, method="update", base="state", history=False):
    from robot import branch_readings as b, return_walk

    methods = b.HISTORIES if history else b.METHODS
    for key, result in repeat_keys(sets, method, base, history=history):
        room, layout, seed = key
        fold = study.folds()[seed]
        held, models = study.models(out, list(observations), fold, methods=(method,))
        if key not in held:
            raise ValueError("wrong policy for this draw")
        scan = b.Scan(return_walk.SPEEDS, trial.gate.SECONDS, method, models[method])
        delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=trial.gate.SECONDS)
        motion = trial.motions(directory, room, ("view-mid-both", layout, seed), delays)
        _, trace = motion(search_move=scan)
        for x, y in zip(scan.observation, observations[key], strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(scan.predictions, predictions[key][methods.index(method)])
        digest = blank_turn_trial.digest(trace)
        if scan.path != result["path"] or digest != result["digest"]:
            raise ValueError("different online path or outcome")
        yield dict(room=room, layout=layout, seed=seed, fold=fold, step=int(bool(scan.lateral)),
                   action=scan.path, change_tick=result["change_tick"], digest=digest)


def report(directory, out, online, *, orders=False):
    leg_trial.controller(directory)
    from robot import branch_readings as b, guard_report, width_pair_report
    from robot.mat_replay import write

    root = directory.parent
    methods = b.HISTORIES if orders else b.METHODS
    controls = (*prior.BASES, *prior.DELAYED) if orders else CONTROLS
    obs = study.histories(root)
    choices, predictions = study.choices(out, obs, verify=True, methods=methods)
    sets, records = collect(directory, choices, predictions, methods=methods)
    arms = (*controls, *methods)
    if orders:
        contrasts = [*HISTORY_PAIRS, *(("state", m) for m in controls)]
    else:
        contrasts = [("update", m) for m in arms if m != "update"]
    eight = eights(sets, arms)
    summary = list(flank_report.totals(sets, METRICS, arms=arms))
    old = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(root / "exp425/summary.tsv")}
    for r in summary:
        if r["arm"] in controls and not prior.agree(r, old[r["condition"], r["layout"], r["arm"]]):
            raise ValueError("changed exp425 control")

    def intervals(batch, metrics):
        return list(width_pair_report.intervals(batch, seed=426, contrasts=contrasts, metrics=metrics))

    write(out / "records.tsv", records)
    write(out / "brier.tsv", list(history_briers(records, methods) if orders else briers(records)))
    write(out / "summary.tsv", summary)
    write(out / "intervals.tsv", intervals(sets, METRICS))
    if orders:
        pairs = [r for a, m in HISTORY_PAIRS for r in changes(sets, [m], arm=a, history=True)]
    else:
        pairs = list(changes(sets, [m for _, m in contrasts]))
    write(out / "changes.tsv", pairs)
    write(out / "eight.tsv", list(flank_report.totals(eight, ("eight_clean",), arms=arms)))
    write(out / "eight-intervals.tsv", intervals(eight, ("eight_clean",)))
    if online and orders:
        trials = [dict(method=m, **row) for m, base in (("motion", "state"), ("track", "update"))
                  for row in exercise(directory, out, sets, obs, predictions, method=m, base=base, history=True)]
        write(out / "online.tsv", trials)
    elif online:
        write(out / "online.tsv", list(exercise(directory, out, sets, obs, predictions)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--orders", action="store_true", help="exp441: paired inputs and motion witnesses")
    args = parser.parse_args()
    report(args.directory, args.out, args.online, orders=args.orders)
