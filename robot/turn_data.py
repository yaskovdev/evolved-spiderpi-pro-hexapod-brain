"""Exp389. Verify the shared first leg and keep only reports delivered by the handoff."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import frozen_sweep_report, leg_trial, mirror_trial, rank_trial


def index(source, split):
    from robot import post_pair_report

    groups = rank_trial.index(source, split)
    histories = post_pair_report.load(source / "histories.npz")
    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("wrong departure population")
    frozen_sweep_report.join(source, groups, extras=())
    return groups, histories


def pairs(group, split):
    from robot import turn_choice

    ref = group["spinhold"]
    if not ref["bend"]:
        return
    for first, (taper, hold) in turn_choice.PAIRS.items():
        original = first == float(ref["bend"])
        if split == "test" and not original:
            continue
        a, b = group[taper], group[hold]
        if original and any(a[k] != ref[k] for k in a if k not in ("arm", "audit")):
            raise ValueError("Taper differs from the original walk")
        if a["handoff"] != b["handoff"]:
            raise ValueError("different handoff times")
        yield first, taper, hold, original, int(a["handoff"]) if a["handoff"] else None


def window(trace, tick, departure):
    from robot import echo_clock, return_body, return_scan, turn_choice

    elapsed, part = divmod(tick - departure, return_body.HZ)
    end = tick // return_body.HZ
    if elapsed < 1 or part or trace["decision"][end - 1, 0] != tick:
        raise ValueError("wrong turn clock")
    n = min(turn_choice.WINDOW, elapsed)
    last = tick // echo_clock.EVERY + 1
    signals = trace["signal"][last - n * return_scan.RATE:last, :4]
    views = trace["decision"][end - n:end, 4:11]
    target = trace["decision"][end - 1, 11:13]
    return elapsed, signals.copy(), views.copy(), trace["action"][tick - 1, :3].copy(), target.copy()


def check(job):
    directory, source, key, batch, history = job
    leg_trial.controller(directory)
    from robot import four_post_report, post_pair_report, region_report, return_body, speed_loop_trial, turn_back_report

    def read(arm):
        fields = (*speed_loop_trial.FIELDS, "views", "detection", "error", "probe", "height_mm")
        return {k: z[f"{arm}_{k}"] for k in fields}

    records, offers = [], []
    condition, layout, seed = key
    with np.load(source / mirror_trial.filename(key)) as z:
        for first, taper, hold, original, tick, goal in batch:
            a, b = read(taper), read(hold)
            if original:
                for name, value in read("spinhold").items():
                    np.testing.assert_array_equal(a[name], value, err_msg=name)
            if not post_pair_report.same_inputs(history, post_pair_report.history(a)):
                raise ValueError("different departure observations")
            if turn_back_report.handoff(a, first, goal) != tick:
                raise ValueError("cannot reproduce the first waypoint from the filtered target")
            changed = four_post_report.change(a, b, len(a["action"]) if tick is None else tick)
            if tick is None and changed is not None:
                raise ValueError("changed motion without an offer")
            for name in ("views", "initial"):
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)
            end = None if tick is None else tick // return_body.HZ
            for name in ("detection", "error"):
                np.testing.assert_array_equal(a[name][:end], b[name][:end], err_msg=name)
            limit = None if tick is None else tick * region_report.STEPS
            np.testing.assert_array_equal(a["height_mm"][:limit], b["height_mm"][:limit])
            np.testing.assert_array_equal(a["probe"][:tick], b["probe"][:tick])
            before = None
            if tick is not None:
                before = int(a["touch"][:limit].any())
                departure = int(history[1][-1, 0])
                inputs = window(a, tick, departure)
                for x, y in zip(inputs, window(b, tick, departure), strict=True):
                    np.testing.assert_array_equal(x, y)
                offers.append(((*key, first), inputs))
            records.append(dict(condition=condition, layout=layout, seed=seed, first=first, original=int(original),
                                turn=tick, changed=changed, before=before))
    return records, offers


def extract(directory, source, out, split, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    groups, histories = index(source, split)
    jobs = []
    for key, history in histories.items():
        g = groups[key]
        batch = [(*pair, int(g["spinhold"]["goal"])) for pair in pairs(g, split)]
        if batch:
            jobs.append((directory, source, key, batch, history))
    rows, keys, windows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (records, offers) in enumerate(pool.map(check, jobs), 1):
            rows.extend(records)
            for k, inputs in offers:
                keys.append(k)
                windows.append(inputs)
            if i % 256 == 0:
                print(i, "departures checked", flush=True)
    elapsed, reports, walls, commands, targets = zip(*windows, strict=True)
    out.mkdir(exist_ok=True, parents=True)
    write(out / f"{split}-pairs.tsv", rows)
    np.savez_compressed(out / f"{split}-turns.npz", keys=keys, elapsed=elapsed, reports=np.concatenate(reports),
                        walls=np.concatenate(walls), commands=commands, targets=targets)
    print(len(rows), "pairs,", len(keys), "handoffs,", sum(r["changed"] is not None for r in rows),
          "changed commands", flush=True)


def load(path):
    from robot import return_scan, turn_choice

    with np.load(path) as z:
        keys = [(c, layout, int(seed), float(first)) for c, layout, seed, first in z["keys"]]
        elapsed = z["elapsed"]
        ends = np.minimum(elapsed, turn_choice.WINDOW).cumsum()[:-1]
        reports = np.split(z["reports"], ends * return_scan.RATE)
        walls = np.split(z["walls"], ends)
        if len(set(keys)) != len(keys):
            raise ValueError("repeated turn")
        return dict(zip(keys, zip(elapsed, reports, walls, z["commands"], z["targets"], strict=True), strict=True))


def replay(histories, windows, split):
    from robot import rank_routes, turn_choice

    for key, history in histories.items():
        scan = rank_routes.replay(history)
        for first in turn_choice.PAIRS:
            k = (*key, first)
            if k in windows:
                if split == "test" and first != scan.original:
                    raise ValueError("turn would change the first waypoint")
                yield k, turn_choice.features(scan, first, *windows[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("source", type=Path, help="exp360 training, test or pilot motions")
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=rank_trial.SPLITS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    extract(args.directory, args.source, args.out, args.split, args.workers)
