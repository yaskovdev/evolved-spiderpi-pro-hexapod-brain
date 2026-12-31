"""Exp388. Rebuild translation and match the uncalibrated gait until the commands diverge."""
from functools import partial

import numpy as np

from robot import mirror_trial, stance_audit, stride_replay, stride_trial as trial


def common(old, new, begin):
    from robot import echo_clock, region_report, return_body

    a, b = old["action"], new["action"]
    n = min(len(a), len(b))
    changes = np.flatnonzero((a[:n] != b[:n]).any(axis=1))
    tick = int(changes[0]) if len(changes) else n
    different = bool(len(changes)) or len(a) != len(b)
    if different and (tick < begin + return_body.HZ or tick % return_body.HZ):
        raise ValueError("actuation changed before the next decision")
    end = tick if different else None
    for k in ("touch", "belly"):
        last = tick * region_report.STEPS if different else None
        np.testing.assert_array_equal(old[k][:last], new[k][:last])
    if "targets" in old:
        np.testing.assert_array_equal(old["targets"][:end], new["targets"][:end])
    np.testing.assert_array_equal(old["q"][:tick + 1 if different else None], new["q"][:tick + 1 if different else None])
    samples = tick // echo_clock.EVERY + 1
    np.testing.assert_array_equal(old["signal"][:samples, 2:], new["signal"][:samples, 2:])
    for k in ("detection", "error"):
        np.testing.assert_array_equal(old[k][:tick // return_body.HZ], new[k][:tick // return_body.HZ])
    np.testing.assert_array_equal(old["decision"][:tick // return_body.HZ, :11],
                                  new["decision"][:tick // return_body.HZ, :11])
    return end


def verify(directory, key, row, trace, begin, ref, *, pilot):
    gait, fit = trial.CASES[row["arm"]]
    weights = trial.calibration(directory)[gait][fit]
    signal = trace["signal"]
    path = stride_replay.integrate(trace["action"], signal, begin, weights)
    np.testing.assert_allclose(path, signal[:, 0] + 1j * signal[:, 1], rtol=0., atol=1e-12)
    if gait == "in20":
        with np.load(stride_replay.previous(directory, pilot) / mirror_trial.filename(key)) as z:
            ref = {k: z["in20_" + k] for k in trace}
        stance_audit.prefix(row, {k: v for k, v in ref.items() if k != "targets"}, trace)
    return dict(first_change=common(ref, trace, begin), odometry=len(path) - 1)


def audit(directory, out, workers, pilot):
    stance_audit.audit(directory, out, pilot, workers, insets=trial.INSETS, verify=partial(verify, pilot=pilot))
