"""Exp409. Show the original choice, the carried label and the new choice on the same clock."""
import argparse
from pathlib import Path

import numpy as np

from robot import clutter_film, flank_trial as gate, lane_fit, leg_trial, midpost_report, midpost_trial
from robot import mirror_trial, rank_report, rank_trial, shared_trial

DEFAULT = ("gate:lanepair", "centre:carry", "centre:lanepair", "centre:spinhold")
NAMES = dict(spinhold="SpinHold", lanepair="LanePair", loosepair="LoosePair")


def film(directory, out, seed, mode, layout, panels, *, gains=False):
    leg_trial.controller(directory)
    from robot import early_routes, flank_film, guard_report, leg_film, region_report

    key = "view-mid-" + mode, layout, seed
    root = directory.parent
    if gains:
        from robot import regret_fit

        study, methods, gate_choices, centre = "410", regret_fit.METHODS, out, root / "exp409"
    else:
        study, methods, gate_choices, centre = "409", lane_fit.METHODS, root / "exp404", out
    groups, models, bounds = {}, {}, []
    for room, source, choices, draw, walk in (
            ("gate", root / "exp397", gate_choices, gate.draw, shared_trial.walk),
            ("centre", centre / "centre", out, midpost_trial.draw, midpost_trial.walk)):
        records = [r for r in guard_report.read(choices / f"{room}-choices.tsv") if region_report.key(r) == key]
        group = {r["arm"]: r for r in guard_report.read(source / "returns.tsv") if region_report.key(r) == key}
        for arm in early_routes.PATHS:
            group.setdefault(arm, group["spinhold"])
        decision = {}
        if records:
            record, = records
            decision[key] = dict(record, bend=float(record["bend"]), goal=int(record["goal"]))
        rank_report.assign({key: group}, decision, methods=methods)
        groups[room] = group
        if not any(p.startswith(room + ":") for p in panels):
            continue
        digest, = [r["motion_sha256"] for r in guard_report.read(source / "audit.tsv")
                   if region_report.key(r) == key and r["arm"] == "spinhold"]
        (out / room).mkdir(exist_ok=True)
        clutter_film.restore(directory, out / room, key, digest, walk=walk)
        models[room] = rank_trial.scene(key, sample=draw).physics()
        bounds.extend(draw(seed, layout)[1])
    groups["centre"]["carry"] = midpost_report.carry(groups["gate"], groups["centre"])

    parts = []
    for panel in panels:
        room, arm = panel.split(":")
        row = groups[room][arm]
        label = f"{room.title()} / {NAMES.get(arm, arm.title())}"
        with np.load(out / room / mirror_trial.filename(key)) as z:
            parts.append(flank_film.motion_panel(models[room], z, dict(row, layout=room), label))
    target = out / f"exp{study}-{mode}-{layout}-{seed}.gif"
    leg_film.render(next(iter(models.values())), parts, target, study, f"{mode.title()} / {layout.title()}",
                    str(seed), layouts=models, bounds=bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=gate.MODES)
    parser.add_argument("layout", choices=[s + "-" + t for s in ("left", "right") for t in gate.STREAMS])
    parser.add_argument("panels", nargs="*", default=DEFAULT, help="room:arm, e.g. centre:straight")
    parser.add_argument("--gains", action="store_true", help="use exp410 decisions on the same rooms")
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.mode, args.layout, args.panels, gains=args.gains)
