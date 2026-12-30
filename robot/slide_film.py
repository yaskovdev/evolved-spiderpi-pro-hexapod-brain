"""Exp321. Four floor models, one controller. Blue numbers are current disc displacements."""
import argparse
from pathlib import Path

import numpy as np

from robot import apartment, guard_report, leg_film, leg_trial, paired_report, return_body, slide_trial

NAMES = dict(ordinary="Original drag", mu34="Friction 0.34", mu68="Friction 0.68", fixed="Fixed")


def film(directory, prior, out, layout, seed, arm):
    def rows(folder):
        return {r["condition"]: r for r in guard_report.read(folder / "returns.tsv")
                if r["layout"] == layout and r["seed"] == str(seed) and r["arm"] == arm}

    data = dict(rows(out), ordinary=rows(prior)["ordinary"])
    walk = data["ordinary"]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    if layout == "patch":
        _, disc, scale = paired_report.track(directory / walk)
        room = apartment.Apartment(start, disc, scale, seed, layout, "ordinary")
    else:
        room = return_body.Room(start, seed, layout, "ordinary")
    model = slide_trial.configure(room, "mu34").physics()
    parts = []
    for floor, label in NAMES.items():
        source = prior if floor == "ordinary" else out
        with np.load(source / f"{floor}-{layout}-{seed}.npz") as z:
            q = z[arm + "_q"]
            # All four discs share the same rest centre. Missing translation axes are fixed at zero.
            q = np.pad(q, ((0, 0), (0, model.nq - q.shape[1])))
            np.testing.assert_allclose(100 * np.linalg.norm(q[-1, 25:27]), float(data[floor]["mat_cm"]))
            parts.append((dict(data[floor], floor=label), q, z[arm + "_action"], None))
    key = f"{layout}-{seed}-{arm}"
    leg_film.render(model, parts, out / f"exp321-{key}.gif", "321", key + "   |   Disc shift", walk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("layout", choices=(*return_body.TRANSFER, "patch"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arm", choices=slide_trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.prior, args.out, args.layout, args.seed, args.arm)
