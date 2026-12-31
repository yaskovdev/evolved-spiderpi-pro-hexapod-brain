"""Exp379. The original gait beside its audited descents from selected poll ticks."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_trial, rank_trial, return_body


def film(out, seed, ticks):
    key, = [k for k in rank_trial.keys("train") if k[-1] == seed]
    name = mirror_trial.filename(key)
    train = out.parent / "exp360/train"
    source = out / "reference" / name
    base, = [r for r in guard_report.read(train / "returns.tsv") if r["seed"] == str(seed) and r["arm"] == "spinhold"]
    rows = {int(r["cut"]): r for r in guard_report.read(out / "branches.tsv") if r["seed"] == str(seed)}
    leg_film.WHY["cut"] = "Forced lowering"
    with np.load(source if source.exists() else train / name) as ref, np.load(out / name) as tails:
        q, action, belly = (ref["spinhold_" + k] for k in ("q", "action", "belly"))

        def panel(r, label, stop, poses, commands, loads):
            when = np.flatnonzero(loads)
            info = dict(label=label, stop=stop, hit=r["hit"], loaded=r["loaded"], part=r["part"],
                        first_s=r["first_s"], belly_s=when[0] / 500 if len(when) else np.inf)
            return info, poses, commands, None

        parts = [panel(base, "SpinHold", base["stop"], q, action, belly)]
        for k in ticks:
            i, = np.flatnonzero(tails["ticks"] == k)
            np.testing.assert_array_equal(tails["q"][i, 0], q[k])
            label = f"Cut at {k / return_body.HZ:.1f} s"
            parts.append(panel(rows[k], label, "cut", np.vstack((q[:k], tails["q"][i])), action[:k],
                               np.r_[belly[:k * 20], tails["belly"][i]]))
    model = rank_trial.scene(key).physics()
    leg_film.render(model, parts, out / f"exp379-{seed}.gif", "379", key[0].split("-")[-1].title(), str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("ticks", type=int, nargs="+")
    args = parser.parse_args()
    film(args.out, args.seed, args.ticks)
