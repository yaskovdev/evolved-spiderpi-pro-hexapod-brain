"""Exp353. Highlight the post only in the replay, and show the first different report and action."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, omit_audit, omit_report, omit_trial as trial
from robot import region_report, return_body, staged_film


def film(prior, weak, out, mode, layout, seed, arm, post, controls):
    condition = f"view-mid-{mode}"
    key = condition, layout, seed
    source = omit_audit.source(prior, weak, mode)
    name = f"{condition}-{layout}-{seed}.npz"
    other = f"{arm}{post}"
    rows = {r["arm"]: r for folder in (source, out) for r in guard_report.read(folder / "returns.tsv")
            if region_report.key(r) == key}
    event, = [r for r in guard_report.read(out / "audit.tsv") if region_report.key(r) == key and r["arm"] == other]

    def stamp(field):
        tick = event[f"first_{field}"]
        return f"{int(tick) / return_body.HZ:g}s" if tick else "-"

    model = trial.transport_trial.scene(seed, condition, layout, delays=0).physics()
    model.geom(f"arena_leg{post}").rgba[:] = [1., .20, .05, 1.]
    with np.load(source / name) as original, np.load(out / name) as omitted:
        panels = [staged_film.panel(model, original, rows[a]) for a in (*controls, arm)]
        panel = staged_film.panel(model, omitted, rows[other])
        panel[0].pop("mark_tick")
        panel[0]["label"] = f"Omit {post}  |  Read {stamp('read')}  |  Act {stamp('action')}"
        panels.append(panel)
    target = out / f"exp353-{mode}-{layout}-{seed}-{other}.gif"
    leg_film.render(model, panels, target, "353", f"{mode}-{layout}   |   Post {post} in red", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp348")
    parser.add_argument("weak", type=Path, help="exp351")
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=trial.MODES)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("arm", choices=trial.SEARCHES)
    parser.add_argument("post", type=int, choices=trial.POSTS)
    parser.add_argument("controls", nargs="*", choices=omit_report.CONTROLS)
    args = parser.parse_args()
    film(args.prior, args.weak, args.out, args.mode, args.layout, args.seed, args.arm, args.post, args.controls)
