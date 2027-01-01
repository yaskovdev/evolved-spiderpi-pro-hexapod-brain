"""Exp446. Show old body positions in departure axes alongside each unmodified six-leg motion."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, search_drift as drift, search_drift_report as report
from robot import view_route_film, view_route_replay, view_route_trial as trial

ARMS = ("retry", "field", "rate", "plus", "refit")


def footer(draw, x, y, row, tick):
    from robot import search_menu_film
    from robot.local_film import BLUE, FONT, INK

    search_menu_film.footer(draw, x, y, row, tick)
    if tick < row["leave"]:
        return
    draw.text((x + 6, y + 67), "Search / cm", fill=INK, font=FONT)
    draw.text((x + 6, y + 89), "Grey: model", fill=INK, font=FONT)
    for path, colour in ((row["actual"], (145, 145, 145)), (row.get("estimate"), BLUE)):
        if path is not None:
            points = [tuple(p) for p in path * [270., -270.] + [x + 235, y + 121]]
            draw.line(points, fill=colour, width=2)
    draw.ellipse((x + 232, y + 118, x + 238, y + 124), fill=INK)
    if "estimate" in row:
        draw.text((x + 6, y + 111), "Blue: estimate", fill=BLUE, font=FONT)
        draw.text((x + 6, y + 133), f"Mean error {row['cm']:.2f} cm", fill=BLUE, font=FONT)


def movies(directory, out, walks, lock, expected):
    from robot import echo_clock, leg_film, path_correction, post_pair_report, settle_trial, view_route_fixed
    from robot.mat_replay import write

    starts = view_route_fixed.collect(directory.parent / "exp429/main")
    routes = report.prior.clocks.read([out / "routes.tsv"])
    if lock:
        fixed, forecasts = report.locked(lock, expected)
    folder = out / "footage"
    folder.mkdir(exist_ok=True)
    ledger = []
    for room, layout, number in walks:
        tag = room, layout, int(number)
        key = trial.early_trial.CONDITION, layout, int(number)
        case, row = starts[tag], routes[tag]
        title = f"{room}-{layout}-{number}"
        if lock:
            if any(row[k] != v for k, v in fixed[tag].items()):
                raise ValueError("different decision from the lock")
            model = trial.scene(directory, room)(key).physics()
            estimates = forecasts[tag][1]
            panels = []
        for m in ARMS:
            route, schedule = row[m], row["schedule"]
            motion = f"{schedule}:{route}"
            ref = case["menus"][schedule][route]
            if ref["inputs"] != row["inputs"] or m == "retry" and ref["digest"] != case["retry"]["digest"]:
                raise ValueError("different departure or baseline")
            target = folder / f"{title}-{route}.npz"
            if not lock:
                if not target.exists():
                    saved, _, trace = view_route_replay.replay(directory, room, key, motion, None)
                    if (saved["digest"] != ref["digest"]
                            or trial.fingerprint(post_pair_report.history(trace)) != row["inputs"]):
                        raise ValueError(f"not the archived motion: {title} {route}")
                    np.savez_compressed(target, **trace)
                continue
            panel = view_route_film.panel(model, target, case, motion, m.title())
            info, q = panel[:2]
            tick = info["leave"]
            actual = q[:tick + 1:echo_clock.EVERY, :2]
            end = np.radians(settle_trial.heading(q[tick]))
            info["actual"] = (actual - actual[-1]) @ path_correction.axes(end)
            if panels:
                np.testing.assert_array_equal(info["actual"], panels[0][0]["actual"])
                with np.load(target) as z:
                    yaw = z["signal"][tick // echo_clock.EVERY, 2]
                estimated = estimates[:, drift.METHODS.index("plus" if m == "refit" else m)]
                info["estimate"] = (estimated - estimated[-1]) @ path_correction.axes(yaw)
                info["cm"] = 100 * np.linalg.norm(info["actual"] - info["estimate"], axis=1).mean()
            panels.append(panel)
            ledger.append(dict(room=room, layout=layout, seed=number, arm=m, path=route, inputs=row["inputs"],
                               schedule=schedule, digest=ref["digest"], cm=info.get("cm")))
        if lock:
            caption = f"{room.title()} / {layout.title()} / search positions relative to departure (dot)"
            leg_film.render(model, panels, out / f"exp446-{title}.gif", "446", caption, number,
                            footer=footer, extra_height=184)
        print(title, flush=True)
    if lock:
        write(out / "films.tsv", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true")
    group.add_argument("--lock", type=Path)
    parser.add_argument("--expected", help="published SHA-256 of the lock")
    parser.add_argument("--walk", nargs=3, metavar=("ROOM", "LAYOUT", "SEED"), action="append", required=True)
    args = parser.parse_args()
    if not args.capture and not args.expected:
        parser.error("rendering requires --expected")
    leg_trial.controller(args.directory)
    movies(args.directory, args.out, args.walk, args.lock, args.expected)
