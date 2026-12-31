"""Exp425. Show the original approach and the same alternative at several decision times."""
import argparse
from pathlib import Path

import numpy as np

from robot import after_shift_trial, blank_turn_report, blank_turn_trial, early_branch_trial as trial
from robot import leg_trial, post_visibility, route_support_film


def immediate(directory, room, key, step, path):
    from robot import guard_report, region_report

    source = "exp413" if step else "exp397" if room == "gate" else "exp409/centre"
    root = directory.parent / source

    def get(table, arm):
        row, = (r for r in guard_report.read(root / f"{table}.tsv")
                if r["arm"] == arm and r.get("room", room) == room and region_report.key(r) == key)
        return row

    row = get("returns", path)
    case, job = {}, None
    if step:
        row["audit"] = get("audit", path)
        job = next(j for j in after_shift_trial.jobs(directory) if (j[1], j[2]) == (room, key))
    else:
        case["menu_sha256"] = get("audit", "spinhold")["motion_sha256"]
    data = route_support_film.recover(directory, room, key, case, job, [row])
    return row, data


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, FONT, INK
    from robot.return_body import HZ

    leave, fork = row["branch"]
    if tick < leave:
        text = "Same search and scan"
    elif fork is None:
        text = "Keep original path"
    elif tick < fork:
        text = f"Original for {(fork - tick) / HZ:.1f} more s"
    else:
        text = f"{row['path']} from {fork / HZ:.0f} s"
    draw.text((left + 6, top), text, fill=BLUE, font=FONT)
    if tick >= leave:
        sensors = [name for name, at in row["signals"].items() if at <= tick]
        note = "New cue: " + (", ".join(sensors) if sensors else "none")
        if not row["post"]:
            note = "No original post strike"
        draw.text((left + 6, top + 21), note, fill=INK, font=FONT)
        elapsed = row["contact_time"]
        draw.text((left + 6, top + 42), f"Time in contact: {elapsed[min(tick, len(elapsed) - 1)]:.2f} s",
                  fill=INK, font=FONT)


def film(out, job, path, saved):
    from robot import leg_film, rank_trial, region_report, staged_film, staged_audit

    directory, room, key, c, _, audit = job
    info, events, results, tracks = trial.walk(job, only={(delay, path) for delay in trial.DELAYS})
    if not info["at2"]:
        raise ValueError("no two-second decision")
    for r in results:
        if blank_turn_trial.strings(r) != saved[room, *key, r["arm"]]:
            raise ValueError("different delayed motion")
    ref = results[0]
    now, data = immediate(directory, room, key, bool(c["reveal"]), path)
    start = info["departure"]
    immediate_trace = {k.removeprefix(path + "_"): v for k, v in data.items() if k.startswith(path + "_")}
    changed = staged_audit.divergence(tracks[ref["arm"]], immediate_trace)
    if changed is not None and changed < start:
        raise ValueError("changed search in immediate motion")
    data.update({f"{a}_{k}": v for a, t in tracks.items() for k, v in t.items()})
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    panels = []
    post = ref["obstacle"].startswith("leg")
    first = round(500 * float(ref["first_s"])) if post else None
    now.update(path=path, fork_tick=start, delay=0)
    for r in (ref, now, *results[1:]):
        arm, fork = r["arm"], r["fork_tick"]
        part = staged_film.panel(model, data, r)
        row = part[0]
        delay = row.pop("delay")
        row["label"] = "Original" if fork is None else f"After {delay} s" if delay else "At departure"
        if c["reveal"]:
            tick = int(c["tick"])
            side = "left" if int(c["reveal"]) > 0 else "right"
            row["delay"] = tick, tick + int(audit["override"]), "Step " + side
        row["branch"] = start, fork
        row["post"] = post
        row["signals"] = {}
        for e in events:
            k = e["tick"]
            if (post and e["post"] == ref["obstacle"] and start < k and (fork is None or k <= fork)
                    and k * region_report.STEPS <= first):
                name = e["sensor"]
                row["signals"][name] = min(k, row["signals"].get(name, k))
        contacts = (data[arm + "_touch"] != 0).cumsum()
        row["contact_time"] = np.r_[0., contacts[region_report.STEPS - 1::region_report.STEPS] / 500]
        np.testing.assert_allclose(row["contact_time"][-1], float(r["contact_s"]), rtol=0., atol=1e-10)
        panels.append(part)
    _, layout, seed = key
    target = out / f"exp425-{room}-{layout}-{seed}.gif"
    title = f"{room.title()} / Both / {layout.title()} / {path}"
    leg_film.render(model, panels, target, "425", title, str(seed), footer=footer, extra_height=66)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", nargs=4, metavar=("ROOM", "LAYOUT", "SEED", "PATH"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    jobs = {(j[1], j[2][1], j[2][2]): j for j in trial.jobs(args.directory)}
    saved = blank_turn_report.indexed(args.out / "returns.tsv")
    for room, layout, seed, path in args.walk:
        film(args.out, jobs[room, layout, int(seed)], path, saved)
