"""Exp356. Compare the same start before and after the rear posts move."""
import argparse
from pathlib import Path

import numpy as np

from robot import enclosure_trial, frozen_sweep_trial as trial, guard_report, leg_film, mirror_trial
from robot import return_body, return_scan, sector_blocks, sector_trial
from robot import staged_film


STREAMS = tuple(f"{room}-{s}" for room in sector_trial.ROOMS for s in sector_blocks.STREAMS)


def film(out, seed, mode, panels):
    condition = f"view-mid-{mode}"
    sectors = panels[0].split(":")[0] in STREAMS
    enclosure = enclosure_trial.FIRST <= seed < enclosure_trial.FIRST + enclosure_trial.COUNT
    study = "362" if sectors else "358" if enclosure else "356"
    rows = {(r["layout"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if r["condition"] == condition and int(r["seed"]) == seed}
    parts, models = [], {}
    for panel in panels:
        shape, arm = panel.split(":")
        if sectors:
            layout = sector_trial.layout(seed, *shape.split("-"))
        elif enclosure:
            layout = enclosure_trial.layout(seed, shape)
        else:
            if shape not in ("original", "shift"):
                raise ValueError("expected original or shift")
            layout = trial.layout(seed, shape == "shift")
        key = condition, layout, seed
        if layout not in models:
            if sectors:
                models[layout] = enclosure_trial.scene(key, sample=sector_trial.draw).physics()
            else:
                models[layout] = (enclosure_trial.scene if enclosure else trial.scene)(key).physics()
        row = rows[layout, arm] if (layout, arm) in rows else rows[layout, "spinhold"]
        if row["arm"] != arm and (arm not in trial.EXTRA or row["bend"] and float(row["bend"]) == 0.):
            raise ValueError("missing motion")
        with np.load(out / mirror_trial.filename(key)) as z:
            part = staged_film.panel(models[layout], z, row)
            if sectors:
                part[0]["sectors"] = {int(d[0]): d[4:11] for d in z[row["arm"] + "_decision"]}
        info = part[0]
        info.pop("mark_tick")
        name = {"spinhold": "SpinHold", "lookplan": "LookPlan"}.get(arm, arm.title())
        if arm in trial.EXTRA:
            if info["interrupt"]:
                start = int(info["interrupt"])
                info["review"] = start, start + len(return_scan.LOOKS) * return_body.HZ
            if arm == "finish":
                info["arm"] = "lookplan" if row["accepted"] == "1" else "look"
                name += " / " + {"0": "keep", "1": "switch", "": "no choice"}[row["accepted"]]
            elif info["arm"] == "spinhold":
                name += " / no sweep"
        info["label"] = f"{shape.title()} / {name}"
        parts.append(part)
    target = out / f"exp{study}-{mode}-{seed}.gif"
    passage = "-".join(next(iter(models)).split("-")[:2]) if enclosure or sectors else trial.layout(seed, False)
    title = f"{mode.title()}   |   {passage}"
    leg_film.render(next(iter(models.values())), parts, target, study, title, str(seed), layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.omit_trial.MODES)
    options = [f"{s}:{a}" for s in ("original", "shift", *enclosure_trial.CELLS, *STREAMS)
               for a in (*trial.CONTROLS, *trial.EXTRA)]
    parser.add_argument("panels", nargs="+", choices=options)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.panels)
