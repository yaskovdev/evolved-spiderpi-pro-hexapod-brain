"""Exp355. Mark the complete branch taken by each out-of-fold selector."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, look_value, mirror_trial, omit_audit, omit_trial, region_report
from robot import return_body, return_scan, staged_film, transport_trial


def film(prior, weak, closer, out, mode, layout, seed, controls=False):
    key = f"view-mid-{mode}", layout, seed
    source = omit_audit.source(prior, weak, mode)
    rows = {r["arm"]: r for folder in (source, closer)
            for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key}
    choice, = [r for r in guard_report.read(out / "choices.tsv") if region_report.key(r) == key]
    model = transport_trial.scene(seed, "view-mid-ordinary", layout, delays=0).physics()
    arms = ("stock", "slow", "region", choice["bothsteps"]) if controls else look_value.BRANCHES
    panels = []
    for arm in arms:
        folder = closer if arm in ("look", "lookplan") else source
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, rows[arm])
        info = part[0]
        info.pop("mark_tick")
        if info.get("interrupt"):
            tick = int(info["interrupt"])
            info["review"] = tick, tick + len(return_scan.LOOKS) * return_body.HZ
        if arm == "lookplan":
            info["label"] = "LookPlan"
        selected = [a for a, k in zip(("Start", "Finish", "BothSteps"), look_value.RULES, strict=True)
                    if choice[k] == arm]
        if selected:
            info["label"] += "   |   " + ", ".join(selected)
        panels.append(part)
    target = out / f"exp355-{mode}-{layout}-{seed}.gif"
    title = f"{mode.title()}   |   {layout}   |   Choice at {int(choice['interrupt']) / return_body.HZ:g} s"
    leg_film.render(model, panels, target, "355", title, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp348")
    parser.add_argument("weak", type=Path, help="exp351")
    parser.add_argument("closer", type=Path, help="exp354")
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=omit_trial.MODES)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    film(args.prior, args.weak, args.closer, args.out, args.mode, args.layout, args.seed, args.controls)
