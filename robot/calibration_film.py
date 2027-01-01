"""Exp453. Pair the old film requests with their calibrated replays on the same clock."""
import argparse
from pathlib import Path
from zipfile import Path as ZipPath

import numpy as np

from robot import approach_deadline as study, approach_deadline_report as clocks, blank_turn_trial, leg_trial
from robot import query_deadline_report as archive, view_route_film, view_route_trial as trial

FILMS = "e614ed8f22e3be28c0c15951ad6b94987848c84d24ba46c8f36c909dd30b534b"


def requests(path):
    from robot import guard_report

    with archive.archive(path, FILMS) as z:
        rows = guard_report.read(ZipPath(z, "exp452/main/films.tsv"))
    distinct = {}
    for r in rows:
        key = r["room"], r["layout"], int(r["seed"]), r["request"]
        if distinct.setdefault(key, r)["digest"] != r["digest"]:
            raise ValueError("different motions for the same film request")
    return distinct


def filename(key, row):
    room, layout, seed, request = key
    return f"{room}-{layout}-{seed}-{request.split(':')[-1]}-{row['seconds']}.npz"


def controls(path, selected):
    rows = clocks.read([path], "arm")
    return {k: dict(rows[k], seconds=study.SHORT) for k in sorted(selected)}


def capture(directory, cases, out):
    out.mkdir(parents=True, exist_ok=False)
    for key, r in cases.items():
        room, layout, seed, request = key
        start = trial.early_trial.CONDITION, layout, seed
        _, track, _ = study.motion(directory, room, start, request, int(r["seconds"]))
        np.savez_compressed(out / filename(key, r), **track)
        print(filename(key, r), flush=True)


def fields(track):
    d = track["decision"]
    return dict(signal=track["signal"], observations=d[:, :13], proposed=d[:, 13:17], rest=d[:, 17],
                views=track.get("views", np.empty((0, 10))), commands=track["action"][:, :3],
                scanning=track["action"][:, 3],
                **{k: track[k] for k in ("q", "initial", "touch", "belly", "height_mm", "probe", "detection", "error")})


def differences(before, after):
    a, b = fields(before), fields(after)
    return {name: int(not np.array_equal(x, b[name], equal_nan=True)) for name, x in a.items()}


def load(folder, key, row, ref):
    with np.load(folder / filename(key, row)) as z:
        track = {k: z[k] for k in z.files}
    if blank_turn_trial.digest(track) != ref["digest"]:
        raise ValueError(f"film does not match scored motion: {key}")
    return track


def ending(starts, extended, key, seconds):
    if extended is None:
        return starts[key]
    schedule, path = key[-1].split(":")
    base = starts[key[:3]]["menus"][schedule][path]
    row = clocks.alternatives(base, extended.get(key))["finish"]
    if int(seconds) != (study.SHORT if row is base else study.LONG):
        raise ValueError(f"film deadline has changed: {key}")
    return {**base, **row, "departure": base["departure"]}


def footer(draw, x, y, row, tick):
    from robot import search_menu_film
    from robot.local_film import BLUE, FONT

    if "timing" in row:
        search_menu_film.footer(draw, x, y, row, tick)
    else:
        elapsed = row["elapsed"]
        draw.text((x + 6, y), f"Time in contact: {elapsed[min(tick, len(elapsed) - 1)]:.2f} s", fill=BLUE, font=FONT)
    for i, (name, values) in enumerate((("Proposed", row["proposed"]), ("Sent", row["sent"]))):
        k = np.searchsorted(values[:, 0], tick, side="right") - 1
        if k >= 0 and tick < len(row["sent"]):
            vector = "  ".join(f"{v:+.3f}" for v in values[k, 1:])
            draw.text((x + 6, y + 63 + 21 * i), f"{name}: {vector}", fill=BLUE, font=FONT)


def render(directory, cases, old, new, out, selected):
    from robot import leg_film, region_report, staged_film
    from robot.mat_replay import write

    records, panels = [], {}
    for key, record in cases.items():
        room, layout, seed, request = key
        tag = room, layout, seed
        rows = [ending(short, extended, key, record["seconds"]) for _, short, extended in (old, new)]
        if rows[0]["digest"] != record["digest"]:
            raise ValueError("wrong original film")
        traces = [load(files, key, record, row) for (files, _, _), row in zip((old, new), rows, strict=True)]
        changes = differences(*traces)
        records.append(dict(room=room, layout=layout, seed=seed, request=request, seconds=record["seconds"],
                            old=rows[0]["digest"], new=rows[1]["digest"], **changes))
        if (*tag, record["arm"]) not in selected:
            continue
        if tag not in panels:
            start = trial.early_trial.CONDITION, layout, seed
            panels[tag] = trial.scene(directory, room)(start).physics(), []
        model, parts = panels[tag]
        for label, (folder, starts, _), row, trace in zip(("Old", "New"), (old, new), rows, traces, strict=True):
            if request in study.BASES:
                part = staged_film.panel(model, {f"{request}_{k}": v for k, v in trace.items()}, row, label + " / ")
                hits = np.cumsum(trace["touch"] != 0)
                part[0]["elapsed"] = np.r_[0., hits[region_report.STEPS - 1::region_report.STEPS] / 500]
                np.testing.assert_allclose(part[0]["elapsed"][-1], float(row["contact_s"]), atol=1e-10, rtol=0.)
            else:
                case = dict(offers=starts[tag]["offers"], applied=row)
                part = view_route_film.panel(model, folder / filename(key, record), case, "applied",
                                             f"{label} / {record['arm'].title()}")
            part[0]["proposed"] = trace["decision"][:, [0, 13, 14, 15]]
            part[0]["sent"] = np.column_stack((np.arange(len(trace["action"])), trace["action"][:, :3]))
            parts.append(part)
        selected.remove((*tag, record["arm"]))
    if selected:
        raise ValueError(f"no such distinct film request: {selected}")
    out.mkdir(parents=True, exist_ok=True)
    write(out / "traces.tsv", records)
    for (room, layout, seed), (model, parts) in panels.items():
        target = out / f"exp453-{room}-{layout}-{seed}.gif"
        leg_film.render(model, parts, target, "453", f"{room.title()} / {layout.title()}", str(seed),
                        footer=footer, extra_height=110)
        print(target, flush=True)


def source(folder, menus, extended=None):
    from robot import view_route_fixed

    if extended is None:
        return folder, clocks.read([menus], "arm"), None
    return folder, view_route_fixed.collect(menus), clocks.read([extended], "request")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("films", type=Path, help="published exp452.zip or controls.tsv for --controls")
    parser.add_argument("out", type=Path)
    parser.add_argument("--controls", action="store_true", help="compare selected original controls at 64 seconds")
    for name in ("--old", "--new"):
        parser.add_argument(name, type=Path, nargs="+", help="footage with controls.tsv or menu dir and extended.tsv")
    parser.add_argument("--walk", nargs=4, action="append", default=[], metavar=("ROOM", "LAYOUT", "SEED", "ARM"))
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    selected = {(room, layout, int(seed), arm) for room, layout, seed, arm in args.walk}
    if args.controls and not selected:
        parser.error("select at least one control")
    cases = controls(args.films, selected) if args.controls else requests(args.films)
    if not args.old and not args.new:
        capture(args.directory, cases, args.out)
    elif args.old and args.new and len(args.old) == len(args.new) == (2 if args.controls else 3):
        render(args.directory, cases, source(*args.old), source(*args.new), args.out, selected)
    else:
        parser.error("provide both motion sets or neither")
