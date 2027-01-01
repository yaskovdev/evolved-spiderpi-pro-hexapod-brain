"""Exp445. Show Field's point risks on the paths actually selected by each policy."""
import argparse
from pathlib import Path

import numpy as np

from robot import body_query_report as report, leg_trial, view_route_film, view_route_replay, view_route_trial as trial


def footer(draw, x, y, row, tick):
    from robot import search_menu_film
    from robot.local_film import BLUE, FONT

    search_menu_film.footer(draw, x, y, row, tick)
    if tick >= row["leave"]:
        risk = row["field"]
        draw.text((x + 6, y + 63), f"Field peak {risk.max():.2f}   |   25 positions", fill=BLUE, font=FONT)
        for i, value in enumerate(risk):
            left = x + 6 + i * 12
            draw.rectangle((left, y + 83, left + 10, y + 94),
                           fill=(round(238 - 47 * value), round(242 - 189 * value), round(246 - 221 * value)))


def movies(directory, out, lock, walks, capture):
    from robot import body_query as query, leg_film, post_pair_report, view_route_fixed
    from robot.mat_replay import write

    starts = view_route_fixed.collect(directory.parent / "exp429/main")
    routes = report.clocks.read([out / "routes.tsv"])
    if not capture:
        fixed, scores = report.forecast(lock)
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    ledger = []
    for room, layout, number, other in walks:
        tag = room, layout, int(number)
        case, row = starts[tag], routes[tag]
        key = trial.early_trial.CONDITION, layout, int(number)
        schedule = row["schedule"]
        if other not in ("many", "sweep", "blind", "yaw", "echo", "sectors") or not row["inputs"]:
            raise ValueError("expected a comparator and a departure")
        title = f"{room}-{layout}-{number}"
        if not capture:
            model = trial.scene(directory, room)(key).physics()
            panels = []
            if any(row[k] != v for k, v in fixed[tag].items()):
                raise ValueError("routes differ from decision lock")
        for arm in ("retry", other, "field", "min"):
            route = row[arm]
            ref = case["menus"][schedule][route]
            if ref["inputs"] != row["inputs"] or arm == "retry" and ref["digest"] != case["retry"]["digest"]:
                raise ValueError("unmatched departure")
            motion = f"{schedule}:{route}"
            target = folder / f"{title}-{route}.npz"
            if capture:
                if not target.exists():
                    saved, _, trace = view_route_replay.replay(directory, room, key, motion, None)
                    if (saved["digest"] != ref["digest"]
                            or trial.fingerprint(post_pair_report.history(trace)) != row["inputs"]):
                        raise ValueError(f"different six-leg motion: {title} {route}")
                    np.savez_compressed(target, **trace)
                continue
            panel = view_route_film.panel(model, target, case, motion, arm.title())
            values = scores[tag][0][query.FIELDS.index("field"), query.ROUTES.index(route)]
            panel[0]["field"] = values
            panels.append(panel)
            ledger.append(dict(room=room, layout=layout, seed=number, arm=arm, path=route, schedule=schedule,
                               inputs=row["inputs"], digest=ref["digest"], peak=values.max()))
        if not capture:
            caption = f"{room.title()} / {layout.title()} / darker red: higher predicted footprint risk"
            leg_film.render(model, panels, out / f"exp445-{title}.gif", "445", caption, number,
                            footer=footer, extra_height=100)
        print(title, flush=True)
    if not capture:
        write(out / "films.tsv", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--walk", nargs=4, metavar=("ROOM", "LAYOUT", "SEED", "OTHER"), action="append", required=True)
    args = parser.parse_args()
    if not args.capture and not args.lock:
        parser.error("rendering needs --lock")
    leg_trial.controller(args.directory)
    movies(args.directory, args.out, args.lock, args.walk, args.capture)
