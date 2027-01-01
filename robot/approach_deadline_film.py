"""Show matched endings, including alternative descents at the short deadline."""
import argparse
from pathlib import Path

import numpy as np

from robot import approach_deadline as study, approach_deadline_report as report, blank_turn_trial
from robot import command_preview, flank_hypotheses, leg_trial, view_route_film, view_route_trial as trial

PANELS = (("retry", "short"), ("retry", "finish"), ("pass", "finish"), ("gap", "short"), ("gap", "finish"))
QUERIES = (("retry", "finish"), ("field", "short"), ("field", "finish"),
           ("min", "finish"), ("rate", "finish"), ("plus", "finish"))
COUNTS = tuple((arm, "finish") for arm in ("retry", "field", "tube", "peak", "repeat", "coverage"))
DISTRIBUTION = tuple((arm, "finish") for arm in ("retry", "peak", "zero", "mean", "binary", "look"))
ROOMS = tuple((arm, "finish") for arm in ("retry", "mixed", "directions", "distant", "gateonly", "centreonly"))
FLANKS = tuple((arm, "finish") for arm in ("retry", *flank_hypotheses.METHODS))
PREVIEW = tuple((arm, "finish") for arm in ("retry", *command_preview.METHODS))


def footer(draw, x, y, row, tick):
    from robot import search_menu_film
    from robot.local_film import BLUE, FONT
    from robot.return_body import HZ

    search_menu_film.footer(draw, x, y, row, tick)
    if tick >= study.SHORT * HZ:
        draw.text((x + 6, y + 63), row["late"], fill=BLUE, font=FONT)


def movies(directory, routes, out, walks, capture, queries=None, counts=None, distribution=None, rooms=None, flanks=None,
           preview=None):
    from robot import leg_film, post_pair_report, view_route_fixed
    from robot.mat_replay import write

    starts = view_route_fixed.collect(directory.parent / "exp429/main")
    choices = report.read([routes])
    experiment, panels = ("447", QUERIES) if queries else ("444", PANELS)
    if counts:
        experiment, panels = "448", COUNTS
    if distribution:
        experiment, panels = "449", DISTRIBUTION
    if rooms:
        experiment, panels = "450", ROOMS
    if flanks:
        experiment, panels = "451", FLANKS
    if preview:
        experiment, panels = "452", PREVIEW
    source = preview or flanks or rooms or distribution or counts or queries or out / "extended.tsv"
    extended = report.read([source], "request")
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    ledger = []
    for room, layout, number in walks:
        seed = int(number)
        tag = room, layout, seed
        key = trial.early_trial.CONDITION, layout, seed
        case, choice = starts[tag], choices[tag]
        title = f"{room}-{layout}-{seed}"
        schedule = choice["schedule"]
        if not choice["inputs"] or choice["inputs"] != case["retry"]["inputs"]:
            raise ValueError("expected a matched departure")
        if not capture:
            model = trial.scene(directory, room)(key).physics()
            parts = []
        for arm, clock in panels:
            route = choice[arm]
            request = f"{schedule}:{route}"
            old = case["menus"][schedule][route]
            if old["inputs"] != choice["inputs"] or arm == "retry" and old["digest"] != case["retry"]["digest"]:
                raise ValueError("changed input or Retry decision")
            endings = report.alternatives(old, extended.get((*tag, request)))
            ref = endings[clock]
            seconds = study.SHORT if ref is old else study.LONG
            target = folder / f"{title}-{route}-{seconds}.npz"
            if capture:
                if not target.exists():
                    _, trace, _ = study.motion(directory, room, key, request, seconds)
                    if (blank_turn_trial.digest(trace) != ref["digest"]
                            or trial.fingerprint(post_pair_report.history(trace)) != choice["inputs"]):
                        raise ValueError(f"different replay: {title} {request}")
                    np.savez_compressed(target, **trace)
                continue
            row = {**old, **ref, "schedule": schedule, "departure": old["departure"]}
            name = ("Survey " if arm in ("gap", "pass") else "") + arm.title()
            part = view_route_film.panel(model, target, dict(case, ending=row), "ending", name + " / " + clock.title())
            late = endings["late"] is ref
            part[0]["late"] = ("No extension needed" if not study.needed(old) else
                               "Late: stop at 64 s" if endings["late"] is old else "Late: allow 96 s")
            parts.append(part)
            ledger.append(dict(room=room, layout=layout, seed=seed, arm=arm, clock=clock, request=request,
                               inputs=old["inputs"], seconds=seconds, late=int(late), digest=ref["digest"]))
        if not capture:
            timing = "finish up to 96 s" if all(c == "finish" for _, c in panels) else "short 64 s, finish up to 96 s"
            label = f"{room.title()} / {layout.title()} / {timing}"
            leg_film.render(model, parts, out / f"exp{experiment}-{title}.gif", experiment, label, number,
                            footer=footer, extra_height=88)
        print(title, flush=True)
    if not capture:
        write(out / "films.tsv", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--queries", type=Path, metavar="EXTENDED", help="exp447 panels using exp444's extended.tsv")
    mode.add_argument("--counts", type=Path, metavar="EXTENDED", help="exp448 panels using exp444's extended.tsv")
    mode.add_argument("--distribution", type=Path, metavar="EXTENDED", help="exp449 panels using exp444's extended.tsv")
    mode.add_argument("--rooms", type=Path, metavar="EXTENDED", help="exp450 panels using exp444's extended.tsv")
    mode.add_argument("--flanks", type=Path, metavar="EXTENDED", help="exp451 panels using exp444's extended.tsv")
    mode.add_argument("--preview", type=Path, metavar="EXTENDED", help="exp452 panels using exp444's extended.tsv")
    parser.add_argument("--walk", nargs=3, metavar=("ROOM", "LAYOUT", "SEED"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    movies(args.directory, args.routes, args.out, args.walk, args.capture, args.queries, args.counts,
           args.distribution, args.rooms, args.flanks, args.preview)
