"""Exp399. Render the actual choices and trajectories of the two transfer rules."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from robot import clutter_film, leg_trial, shared_trial, twin_fit


def film(directory, out, seed, mode, panels, *, study="399", methods=twin_fit.METHODS):
    leg_trial.controller(directory)
    from robot import flank_film, guard_report, region_report

    source = directory.parent / "exp397"
    choices = {region_report.key(r): r for r in guard_report.read(out / "gate-choices.tsv")}
    digests = {region_report.key(r): r["motion_sha256"] for r in guard_report.read(source / "audit.tsv")
               if r["arm"] == "spinhold"}
    for layout in dict.fromkeys(p.split(":")[0] for p in panels):
        key = f"view-mid-{mode}", layout, seed
        clutter_film.restore(directory, out, key, digests[key], walk=shared_trial.walk)

    def selected(group, arm):
        ref = group["spinhold"]
        if arm in shared_trial.gate.WIDE and not ref["bend"]:
            return ref
        if arm not in methods:
            return group[arm]
        return group[choices[region_report.key(ref)][arm]] if ref["bend"] else ref

    experiment = SimpleNamespace(draw=shared_trial.gate.draw, selected=selected)
    flank_film.film(out, seed, mode, panels, study=study, experiment=experiment, ledger=source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=shared_trial.gate.MODES)
    parser.add_argument("panels", nargs="+", help="layout:arm")
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.mode, args.panels)
