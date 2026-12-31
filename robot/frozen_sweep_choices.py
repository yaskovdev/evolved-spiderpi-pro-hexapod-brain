"""Exp356. Replay the late decisions from a compact archive without the held-out physics traces."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from robot import frozen_sweep_report, leg_trial, mirror_trial


def extract(out, groups):
    from robot import look_value, return_body, return_scan

    bank = {}
    span = len(return_scan.LOOKS) * return_body.HZ
    for key, group in groups.items():
        if "finish" not in group or not group["finish"]["interrupt"]:
            continue
        row = group["finish"]
        name = mirror_trial.filename(key)
        with np.load(out / name) as z:
            samples = look_value.prefix(z["finish_signal"], z["finish_decision"],
                                        int(row["departure"]) - span, int(row["interrupt"]) + span)
            for field, data in zip(("signal", "decision", "rest"), samples, strict=True):
                bank[f"{name}_{field}"] = data
            if row["accepted"]:
                bank[f"{name}_change"] = z["finish_change"]
    np.savez_compressed(out / "histories.npz", **bank)


def predict(train, delta, test):
    """Solve the Gaussian system with its constant term independently of the online interpolator."""
    scale = np.maximum(train.std(axis=0), .05)
    x = train / scale
    n, columns = x.shape
    system = np.ones((n + 1, n + 1))
    system[-1, -1] = 0.
    system[:-1, :-1] = np.exp(-cdist(x, x, "sqeuclidean") / (2 * columns)) + .2 * np.eye(n)
    weights = np.linalg.solve(system, np.vstack((delta, np.zeros(delta.shape[1]))))
    kernels = np.exp(-cdist(test / scale, x, "sqeuclidean") / (2 * columns))
    return kernels @ weights[:-1] + weights[-1]


def verify(out, groups):
    from robot import frozen_sweep, look_value

    train = frozen_sweep.training(out.parent / "exp354", out.parent / "exp355")
    with np.load(out / "training.npz") as z:
        for field, data in train.items():
            np.testing.assert_array_equal(z[field], data)
    if set(train["seeds"]).intersection(k[2] for k in groups):
        raise ValueError("holdout draw in training data")
    inputs, logged, choices = [], [], []
    with np.load(out / "histories.npz") as z:
        unused = set(z.files)
        for key, group in groups.items():
            if "finish" not in group:
                continue
            row, plan = group["finish"], group["lookplan"]
            if not row["interrupt"]:
                if row["accepted"]:
                    raise ValueError("choice without a second sweep")
                continue
            name = mirror_trial.filename(key)
            fields = [f"{name}_{k}" for k in ("signal", "decision", "rest")]
            unused.difference_update(fields)
            _, x = look_value.features(*(z[k] for k in fields), int(row["departure"]), plan)
            if np.isfinite(x).all() != bool(row["accepted"]):
                raise ValueError(f"wrong decision opportunity: {key}")
            if row["accepted"]:
                inputs.append(x)
                logged.append(z[f"{name}_change"])
                unused.remove(f"{name}_change")
                choices.append(int(row["accepted"]))
        if unused:
            raise ValueError("extra decision data")
    solved = predict(train["x"], train["delta"], np.asarray(inputs))
    np.testing.assert_allclose(solved, logged, atol=1e-12, rtol=0.)
    contact, hit, clean = solved.T
    np.testing.assert_array_equal((contact < 0.) & (hit >= 0.) & (clean > 0.), choices)
    print(len(inputs), "offers,", sum(choices), "accepted, largest forecast error", np.max(abs(solved - logged)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    parser.add_argument("--extract", action="store_true", help="export from the complete physics traces first")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    groups = frozen_sweep_report.index(args.out)
    if args.extract:
        extract(args.out, groups)
    verify(args.out, groups)
