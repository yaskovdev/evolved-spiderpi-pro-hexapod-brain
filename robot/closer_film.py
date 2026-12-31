"""Exp354. Synchronise the four continuations with the unmodified walks and the extra window."""
import argparse
from pathlib import Path

import numpy as np

from robot import closer_route, guard_report, leg_film, mirror_trial, omit_audit, omit_report, omit_trial
from robot import return_body, return_scan, staged_film, transport_trial


def film(prior, weak, out, layout, seed, panels):
    rows = {(r["condition"], r["arm"]): r for folder in (prior, weak, out)
            for r in guard_report.read(folder / "returns.tsv") if r["layout"] == layout and int(r["seed"]) == seed}
    model = transport_trial.scene(seed, "view-mid-ordinary", layout, delays=0).physics()
    parts = []
    for panel in panels:
        mode, arm = panel.split(":")
        condition = f"view-mid-{mode}"
        folder = out if arm in closer_route.RULES else omit_audit.source(prior, weak, mode)
        with np.load(folder / mirror_trial.filename((condition, layout, seed))) as z:
            part = staged_film.panel(model, z, rows[condition, arm], mode.title() + " / ")
        info = part[0]
        if info.get("interrupt"):
            start = int(info["interrupt"])
            label = {"lookplan": "LookPlan", "stillplan": "StillPlan"}.get(arm, arm.title())
            info.pop("mark_tick")
            info["label"] = f"{mode.title()} / {label}   |   {start / return_body.HZ:g} s"
            info["review"] = start, start + len(return_scan.LOOKS) * return_body.HZ
        parts.append(part)
    target = out / f"exp354-{layout}-{seed}.gif"
    leg_film.render(model, parts, target, "354", f"{layout}   |   Second look or hold", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("weak", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    arms = (*omit_report.CONTROLS, *closer_route.RULES)
    parser.add_argument("panels", nargs="+", choices=[f"{m}:{a}" for m in omit_trial.MODES for a in arms])
    args = parser.parse_args()
    film(args.prior, args.weak, args.out, args.layout, args.seed, args.panels)
