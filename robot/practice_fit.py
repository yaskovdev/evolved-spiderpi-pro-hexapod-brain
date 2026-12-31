"""Exp420. Substitute complete menus from matched pairs, never individual successful routes."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from robot import clutter_fit, family_fit, frozen_sweep_report, lane_fit, leg_trial, practice_trial as trial, rank_fit

FITS = ("repeat", "shade", "near", "practice")


def steps(out, keys, central):
    from robot import after_shift, early_routes, echo_clock, guard_report, post_pair_report
    from robot import region_report, speed_loop_report

    folder = out / "step"
    choices = guard_report.read(folder / "choices.tsv")
    rows = speed_loop_report.indexed(folder / "returns.tsv")
    histories = post_pair_report.load(folder / "histories.npz")
    runs = {}
    for key, choice in zip(keys, choices, strict=True):
        if region_report.key(choice) != key:
            raise ValueError("different training step schedule")
        g = runs[key] = {"spinhold": rows.pop((*key, "spinhold"))}
        if any(central[key]["spinhold"][k] != v for k, v in g["spinhold"].items()):
            raise ValueError("different initial search")
        if choice["side"]:
            ref = g["reveal"] = rows.pop((*key, "reveal"))
            if not choice["tick"] or ref["moved_before"] != "1" or bool(ref["bend"]) != bool(choice["departure"]):
                raise ValueError("step without a move or wrong departure")
            if ref["bend"]:
                for arm, (offset, _) in early_routes.PATHS.items():
                    r = g[arm] = rows.pop((*key, arm))
                    if float(r["bend"]) != offset or any(
                            ref[k] != r[k] for k in ("goal", "mark_tick", "trigger_tick", "scan_s", "moved_before")):
                        raise ValueError("changed goal or clock after step")
        if bool(choice["departure"]) != (key in histories) or key in histories and "reveal" not in g:
            raise ValueError("unmatched step prefix")
    if rows or not histories.keys() <= runs.keys():
        raise ValueError("unexpected step data")
    frozen_sweep_report.join(folder, runs, extras=())
    groups = {}
    for key, choice in zip(keys, choices, strict=True):
        batch = runs[key]
        old = central[key]["spinhold"]["audit"]
        if any(old[k] != v for k, v in batch["spinhold"]["audit"].items() if k in old):
            raise ValueError("changed load or sensor audit")
        if key not in histories:
            continue
        samples, views, actions = histories[key]
        tick = int(choice["tick"])
        start = samples[tick // echo_clock.EVERY]
        angle = samples[-1, 2] + np.arctan2(views[-1, 12], views[-1, 11])
        shift = after_shift.transverse(start, samples[-1], angle)
        if (len(actions) != int(choice["departure"]) or actions[tick, 2] != .5 * int(choice["side"])
                or not np.isclose(shift, float(choice["transverse_m"]), atol=1e-12, rtol=0.)):
            raise ValueError("wrong step, clock or odometry at departure")
        # In rank_fit, slot zero is the unmodified route from *this* history.
        groups[key] = dict(spinhold=batch["reveal"], **{a: batch[a] for a in early_routes.PATHS})
    return groups, histories


def menus(groups, histories, *, original=None):
    from robot import guard_report, region_report

    x, y, rows = lane_fit.examples(groups, histories, "loose")
    if original is not None:
        with np.load(original / "training.npz") as old:
            np.testing.assert_array_equal(x, old["inputs"])
            for k, v in y.items():
                np.testing.assert_array_equal(v, old[k])
        for r, ref in zip(rows, guard_report.read(original / "departures.tsv"), strict=True):
            if {k: str(v) for k, v in r.items()} != ref:
                raise ValueError("changed Loose training example")
    return {region_report.key(r): (x[i], y["loosepair"][i], r["paired"]) for i, r in enumerate(rows)}


def slots(keys, data):
    for pair in trial.pairs(keys):
        shade = "shade" if all(k in data["shade"] for k in pair) else "old"
        replace = all(k in data[name] for name in ("step", "near") for k in pair)
        for k in pair:
            yield k, dict(repeat="old", shade=shade, near="near" if replace else shade,
                          practice="step" if replace else shade)


def examples(root, out):
    keys = trial.schedule(root, out)
    original = root / "exp404"
    data = dict(old=menus(*lane_fit.rooms(root, original / "train", False), original=original / "loose"))
    central, scans = clutter_fit.load(out / "shade", False, schedule=lambda: keys, draw=trial.draw)
    data["shade"] = menus(central, scans)
    moved, histories = steps(out, keys, central)
    data["step"] = menus(moved, histories)
    near = trial.complete(keys, histories)
    data["near"] = menus(*clutter_fit.load(out / "near", False, schedule=lambda: near,
                                           draw=partial(trial.draw, name="near")))
    return data, list(slots(keys, data))


def training(data, changes):
    """Store each source menu once, with the exact row order used by each fit."""
    menus = {(source, *key): menu for source, batch in data.items() for key, menu in batch.items()}
    index = {key: i for i, key in enumerate(menus)}
    original = [index["old", *key] for key in data["old"]]
    rows = {name: np.array(original + [index[s[name], *k] for k, s in changes]) for name in FITS}
    inputs, labels, paired = zip(*menus.values(), strict=True)
    return dict(keys=np.array(list(menus)), inputs=np.stack(inputs), labels=np.stack(labels),
                paired=np.array(paired), **rows)


def coverage(root, data, changes):
    """Training-only diagnostic for the four common bypasses on exp419 draw 3830023 and their reflections."""
    from robot import guard_report, rank_routes, region_report

    source = root / "exp404"
    sites = {region_report.key(r): json.loads(r["posts"]) for r in guard_report.read(source / "train/placements.tsv")}
    paths = ("taper-48", "hold-36", "hold-48", "wide-60")
    right = [rank_routes.MENU.index(p) for p in paths]
    left = [rank_routes.MENU.index(p.replace("-", "+")) for p in paths]

    def original(name):
        rows = guard_report.read(source / name / "departures.tsv")
        with np.load(source / name / "training.npz") as z:
            return [(region_report.key(r), "old", v) for r, v in zip(rows, z[name + "pair"], strict=True)]

    batches = {name: original(name) for name in lane_fit.GEOMETRIES}
    for method in FITS:
        batches[method] = [(k, s[method], data[s[method]][k][1]) for k, s in changes]
    for name, records in batches.items():
        flags = []
        for key, src, _ in records:
            if src == "old":
                posts = sites[key]
            else:
                posts = trial.draw(key[2], key[1], name="near" if src == "near" else "shade")[1]
            flags.append(any(abs(y) < .025 for x, y in posts))
        for subset in ("all", "overlap", "substitution"):
            if subset == "substitution" and name not in ("practice", "near"):
                continue
            selected = [(k, v) for (k, src, v), overlap in zip(records, flags, strict=True)
                        if subset == "all" or (overlap if subset == "overlap" else src in ("step", "near"))]
            y = np.array([v[:, 2] for _, v in selected]).reshape(-1, len(rank_routes.MENU))
            yield dict(training=name, subset=subset, rows=len(y), draws=len({k[2] for k, _ in selected}),
                       right=y[:, right].any(axis=1).sum(), left=y[:, left].any(axis=1).sum(),
                       either=y[:, right + left].any(axis=1).sum(), fixed=y[:, 1:].any(axis=1).sum())


def train(directory, out):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    data, changes = examples(directory.parent, out)
    if len(data["old"]) != 1134 or len(changes) != 930:
        raise ValueError("wrong training population")
    rows = []
    for key, sources in changes:
        condition, layout, seed = key
        paired = {name + "_pair": data[src][key][2] for name, src in sources.items()}
        rows.append(dict(condition=condition, layout=layout, seed=seed, **sources, **paired))
    write(out / "slots.tsv", rows)
    write(out / "coverage.tsv", list(coverage(directory.parent, data, changes)))
    print({k: len(v) for k, v in data.items()}, "departures", flush=True)
    print(sum(r["shade"] == "shade" for r in rows) // 2, "central pairs,",
          sum(r["practice"] == "step" for r in rows) // 2, "matched step pairs", flush=True)
    seeds = np.unique([k[2] for k in data["old"]])
    rank_fit.check_seeds(seeds)
    arrays = training(data, changes)
    np.savez_compressed(out / "training.npz", **arrays)
    for name in FITS:
        rows = arrays[name]
        print(name, flush=True)
        params = rank_fit.parameters(arrays["inputs"][rows], arrays["labels"][rows], seeds, methods=("point",))
        np.savez_compressed(out / f"{name}.npz", **params, objective=name)


def predictors(out):
    models = {}
    for name in FITS:
        with np.load(out / f"{name}.npz") as z:
            models[name] = family_fit.Predictor(z, name, fits=FITS)
            if name == "repeat":
                seeds = z["seeds"]
            else:
                np.testing.assert_array_equal(seeds, z["seeds"])
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390, exp403 and exp404")
    parser.add_argument("out", type=Path, help="exp420 with checked shade, step and near data")
    args = parser.parse_args()
    train(args.directory, args.out)
