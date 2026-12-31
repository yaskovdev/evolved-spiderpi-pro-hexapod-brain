"""Exp428. Run each distinct guarded action at its own clock with Gain at departure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robot import blank_turn_trial as prior, early_branch_report, early_branch_trial, flank_trial
from robot import leg_trial, recheck_trial, search_menu_prefix, transport_trial


def jobs(directory, out):
    histories, menus = search_menu_prefix.locked(directory, out)
    for _, room, key, choice, _, _ in early_branch_trial.jobs(directory):
        if not choice["tick"]:
            continue
        offers = menus.pop(early_branch_report.identity(choice))
        if any(prior.strings(offers[0])[side] != choice[side] for side in ("left", "right", "reveal")):
            raise ValueError("different permission at the original heading")
        yield directory, room, key, histories[room].pop(key), offers
    if menus or any(histories.values()):
        raise ValueError("extra unstepped prefix")


def walk(job):
    directory, room, key, history, offers = job
    leg_trial.controller(directory)
    from robot import early_audit, post_pair_report, return_walk, search_menu, staged_audit

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=flank_trial.SECONDS)
    motion = early_branch_trial.motions(directory, room, key, delays)
    predict = recheck_trial.models(directory.parent)
    rows, tracks, paths, sides = {}, {}, {}, {}
    ticks = search_menu.available(offers)
    for arm, when in ticks.items():
        scan = search_menu.Scan(return_walk.SPEEDS, arm, predict)
        row, trace = motion(search_move=scan)
        delay, side = search_menu.SCHEDULES[arm]
        search_menu_prefix.compare(scan, offers if when is None else offers[:delay + 1])
        if scan.side != side:
            raise ValueError("a scheduled command was replaced or lost")
        end = when or len(history[2])
        actual = trace["signal"], trace["decision"], trace["action"]
        if not post_pair_report.same_inputs(search_menu_prefix.prefix(history, end),
                                            search_menu_prefix.prefix(actual, end)):
            raise ValueError("changed inputs before the scheduled action")
        recheck_trial.check_choice(row, trace, scan, predict)
        rows[arm] = prior.strings(dict(row, arm=arm))
        tracks[arm], paths[arm], sides[arm] = trace, scan.choice, side

    def compare(rows, tracks, arm, tick):
        path = paths[arm]
        if path and path != "spinhold":
            early_audit.fixed_route(dict(rows[arm], arm=path), tracks[arm])
        else:
            staged_audit.route(rows[arm], tracks[arm])
        if arm == "turn":
            return None
        if staged_audit.divergence(tracks["turn"], tracks[arm]) != tick:
            raise ValueError("changed motion before or after the scheduled decision")
        if sides[arm]:
            delay, _ = search_menu.SCHEDULES[arm]
            if staged_audit.divergence(tracks[f"pause{delay}"], tracks[arm]) != tick:
                raise ValueError("unmatched pause")
        return tick

    return recheck_trial.judge(directory, room, key, rows, tracks, delays, ticks, sides, compare, paths,
                               dict.fromkeys(rows))


def run(job):
    return walk(job)[0]


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import flank_audit
    from robot.mat_replay import write

    work = list(jobs(directory, out))
    flank_audit.donors(directory, directory.parent / "exp412", False)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, results in enumerate(pool.map(run, work), 1):
            rows.extend(results)
            if i % 16 == 0 or i == len(work):
                print(i, "blank turns,", len(rows), "motions checked", flush=True)
    write(out / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
