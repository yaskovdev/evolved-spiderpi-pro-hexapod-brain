"""Exp428. Rebuild Turn before scoring the choice of check and direction."""
import argparse
import math
from pathlib import Path

from robot import blank_turn_report, blank_turn_trial as prior, early_branch_report, flank_trial
from robot import leg_trial, post_visibility, recheck_prefix


def prefix(history, tick):
    from robot import echo_clock, return_body

    signals, views, commands = history
    return (signals[:tick // echo_clock.EVERY + 1, :4], views[:tick // return_body.HZ, :13], commands[:tick, :3])


def opportunities(history):
    from robot import blank_turn_audit, echo_clock, return_body

    reports, views, commands = history
    hz = return_body.HZ
    if (commands.shape != (len(views) * hz, 3) or views.shape[1] != 13
            or reports.shape != (len(commands) // echo_clock.EVERY + 1, 4)):
        raise ValueError("expected only the delivered history up to the final check")
    first = None
    for i, view in enumerate(views):
        tick = (i + 1) * hz
        if view[0] != tick:
            raise ValueError("wrong decision time")
        if view[1] or tick >= flank_trial.SECONDS * hz:
            break
        yaw = reports[tick // echo_clock.EVERY, 2]
        if first is None:
            if abs(yaw - reports[hz // echo_clock.EVERY, 2]) < math.tau:
                continue
            first, origin = i, yaw
        samples, frames, actions = prefix(history, tick)
        gaps, _, sides = blank_turn_audit.options((tick, samples, frames[:, 4:11], actions[-1]))
        yield dict(delay=i - first, tick=tick, yaw=yaw, left=gaps.get(1), right=gaps.get(-1),
                   reveal=sides.get("reveal"))
        if i - first == 5 or abs(yaw - origin) >= math.pi / 2:
            break


def compare(scan, rows):
    from robot import return_body

    expected = [(r["tick"] // return_body.HZ - 1, r["yaw"]) for r in rows]
    if scan.checks != expected:
        raise ValueError("changed heading or time of check")
    for offered, r in zip(scan.offers, rows, strict=True):
        gaps = {s: r[k] for s, k in ((1, "left"), (-1, "right")) if r[k] is not None}
        if offered != gaps:
            raise ValueError("different online permission or clearance")


def check_prior(rows, old):
    if not rows or rows[0]["tick"] != old["first_tick"] or rows[0]["reveal"] != old["initial"]:
        raise ValueError("changed first turn")
    if not old["initial"]:
        choice = next((r for r in rows if r["reveal"]), {})
        if choice.get("tick") != old["retry_tick"] or choice.get("reveal") != old["side"]:
            raise ValueError("changed retry direction or clock")


def check_window(history, rows):
    from robot import return_body

    last = rows[-1]
    end = last["tick"]
    if last["delay"] < 5 and abs(last["yaw"] - rows[0]["yaw"]) < math.pi / 2:
        end += return_body.HZ
        if len(history[2]) < end or (end < flank_trial.SECONDS * return_body.HZ
                                    and not history[1][end // return_body.HZ - 1, 1]):
            raise ValueError("unfinished search window")
    if len(history[2]) != end:
        raise ValueError("missing or extra inputs after last check")


def recreate(directory, checks):
    from robot import blank_turn_audit, region_report, return_body

    root = directory.parent / "exp412"
    old, audits = (blank_turn_report.indexed(root / name) for name in ("returns.tsv", "audit.tsv"))
    histories = {room: {} for room in post_visibility.ROOMS}
    for i, check in enumerate(checks, 1):
        room, key = check["room"], region_report.key(check)
        row, trace, _ = post_visibility.motion(directory, room, key)
        tag = room, *key, "spinhold"
        if (prior.strings(dict(room=room, **row)) != old[tag] or prior.digest(trace) != audits[tag]["digest"]
                or blank_turn_audit.fork(trace)[0] != check["first_tick"]):
            raise ValueError(f"changed original Turn: {tag}")
        full = trace["signal"], trace["decision"], trace["action"]
        hz = return_body.HZ
        end = min(check["first_tick"] // hz + 5, (len(trace["action"]) - 1) // hz, len(trace["decision"])) * hz
        rows = list(opportunities(prefix(full, end)))
        check_prior(rows, check)
        last = rows[-1]["tick"]
        if len(rows) < 6 and abs(rows[-1]["yaw"] - rows[0]["yaw"]) < math.pi / 2:
            last = min(last + hz, end)
        histories[room][key] = tuple(x.copy() for x in prefix(full, last))
        if i % 32 == 0 or i == len(checks):
            print(i, "unstepped motions matched", flush=True)
    return histories


def locked(directory, out, *, verify=True, online=False):
    make = leg_trial.controller(directory)
    from robot import branch_audit, guard_report, post_pair_report, region_report, return_walk, search_menu
    from robot.mat_replay import write

    root = directory.parent
    checks = [r for r in recheck_prefix.locked(directory, root / "exp427") if r["first_tick"]]
    if verify:
        histories = {k: post_pair_report.load(out / f"{k}.npz") for k in post_visibility.ROOMS}
    else:
        if out.exists():
            raise FileExistsError(out)
        histories = recreate(directory, checks)
    originals = {k: post_pair_report.load(root / f"exp425/{k}-online.npz") for k in post_visibility.ROOMS}
    rows, menus = [], {}
    for r in checks:
        room, key = r["room"], region_report.key(r)
        history = histories[room][key]
        through = r["first_tick"]
        if not post_pair_report.same_inputs(prefix(history, through), prefix(originals[room][key], through)):
            raise ValueError("different observations before the original search choice")
        options = list(opportunities(history))
        check_prior(options, r)
        check_window(history, options)
        if online:
            scan = search_menu.Scan(return_walk.SPEEDS, "turn")
            branch_audit.replay_scan(make, history, scan)
            compare(scan, options)
        menus[early_branch_report.identity(r)] = options
        rows.extend(dict(room=room, condition=key[0], layout=key[1], seed=key[2], **a) for a in options)
    if len(menus) != len(checks) or sum(map(len, histories.values())) != len(checks):
        raise ValueError("unpaired search histories")
    if verify:
        for row, saved in zip(rows, guard_report.read(out / "offers.tsv"), strict=True):
            if prior.strings(row) != saved:
                raise ValueError("changed search offer")
    else:
        out.mkdir(parents=True)
        for room, h in histories.items():
            post_pair_report.save(out / f"{room}.npz", h)
        write(out / "offers.tsv", rows)
    return histories, menus


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    records, choices = locked(args.directory, args.out, verify=args.verify, online=True)
    print(len(choices), "blank turns,", sum(map(len, choices.values())), "checks")
