"""Exp321. Compare closed-loop outcomes, not a body re-scored on an unmoving target."""
import argparse
from pathlib import Path

import numpy as np

from robot import bend_report, echo_clock, guard_report, leg_report, region_report, return_body, slide_trial
from robot.mat_replay import write

FLOORS = ("ordinary", *slide_trial.FLOORS)
HZ = return_body.HZ


def first_change(a, b):
    n = min(len(a), len(b))
    delta = np.flatnonzero(np.any(~np.isclose(a[:n], b[:n], atol=1e-10, rtol=0., equal_nan=True), axis=1))
    if len(delta):
        return int(delta[0])
    return n if len(a) != len(b) else None


def prefix(old, new, row):
    arm = row["arm"]
    q, p = old[arm + "_q"], new[arm + "_q"]
    height = new[arm + "_height_mm"]
    assert len(height) == (len(p) - 1) * region_report.STEPS and np.isfinite(height).all()
    assert height.min() == float(row["bottom_mm"]) and height.max() == float(row["lift_mm"])
    if p.shape[1] == 28:
        np.testing.assert_allclose(height[region_report.STEPS - 1::region_report.STEPS], 1000 * p[1:, 27])
    # The old trace has no first touch clock. Exclude even the interval containing the first visible shift.
    moved = np.flatnonzero(np.linalg.norm(q[:, 25:27], axis=1) > 1e-10)
    last = min(len(p), len(q)) - 1
    if len(moved):
        last = min(last, int(moved[0]) - 1)
    if row["disc_tick"]:
        last = min(last, int(row["disc_tick"]) // region_report.STEPS)
    body = first_change(q[:, :25], p[:, :25])
    act = first_change(old[arm + "_action"], new[arm + "_action"])
    sample = first_change(old[arm + "_signal"][:, :4], new[arm + "_signal"][:, :4])
    view = first_change(old[arm + "_decision"][:, :11], new[arm + "_decision"][:, :11])
    sight = min(sample * echo_clock.EVERY if sample is not None else np.inf,
                (view + (row["layout"] != "patch")) * HZ if view is not None else np.inf)
    first = min(body if body is not None else np.inf, act if act is not None else np.inf, sight)
    impacts = [np.flatnonzero(z[arm + "_touch"]) for z in (old, new)]
    obstacle = min((v[0] for v in impacts if len(v)), default=np.inf) / region_report.STEPS
    return dict(prefix_s=last / HZ, body_s=None if body is None else body / HZ,
                command_s=None if act is None else act / HZ, early_body=int(body is not None and body <= last),
                early_command=int(act is not None and act <= last), early_view=int(sight <= last),
                early=int(first <= last), before_both=int(first <= last and first <= obstacle))


def audit(groups, prior, out):
    for floor, layout, first, count in slide_trial.batches():
        for seed in range(first, first + count):
            key = f"{layout}-{seed}.npz"
            with np.load(prior / f"ordinary-{key}") as old, np.load(out / f"{floor}-{key}") as new:
                for arm, r in groups[floor, layout, seed].items():
                    yield dict(condition=floor, layout=layout, seed=seed, arm=arm, **prefix(old, new, r))


def differences(groups):
    for (floor, layout, seed), group in groups.items():
        if floor == "ordinary":
            continue
        for arm, r in group.items():
            ref = groups["ordinary", layout, seed][arm]
            if r["walk"] != ref["walk"] or r["hidden"] != ref["hidden"] or r["ghost"] != ref["ghost"]:
                raise ValueError("mismatched starts or error streams")
            missed = ref["stop"] == "rest" and not int(ref["hit"]) and not int(ref["touch"])
            yield dict(condition=floor, layout=layout, seed=seed, walk=r["walk"], arm=arm,
                       original_miss=int(missed), rescued=int(missed and int(r["clean"])),
                       selected_changed=int(r["selected"] != ref["selected"]),
                       goal_changed=int(r["goal"] != ref["goal"]), bend_changed=int(r["bend"] != ref["bend"]),
                       original_cm=ref["mat_cm"], final_cm=r["mat_cm"],
                       **{m: int(r[m]) - int(ref[m]) for m in region_report.METRICS})


def report(out, prior, verify):
    rows = guard_report.read(out / "returns.tsv")
    old = [r for r in guard_report.read(prior / "returns.tsv")
           if r["condition"] == "ordinary" and r["layout"] != "clear" and r["arm"] in slide_trial.ARMS]
    groups = bend_report.index(old + rows, lambda: slide_trial.batches(FLOORS), slide_trial.ARMS)
    if any(g["still"]["touch"] != "0" or g["still"]["hit"] != "0" for g in groups.values()):
        raise ValueError("bad standing control")
    if verify:
        leg_report.audit(rows, out)
        write(out / "prefix.tsv", list(audit(groups, prior, out)))
    sets = {(floor, layout): [groups[floor, layout, seed] for seed in range(first, first + count)]
            for floor, layout, first, count in slide_trial.batches(FLOORS)}
    for floor in FLOORS:
        sets[floor, "new"] = [g for layout in return_body.TRANSFER for g in sets[floor, layout]]
    summary, pairs = bend_report.summarize(sets, slide_trial.ARMS)
    delta = list(differences(groups))
    for r in summary:
        floor, layout, arm = r["condition"], r["layout"], r["arm"]
        if layout == "new" or arm in ("region", "simple"):
            print(floor, layout, arm, r["touch"], r["hit"], r["clean"])
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)
    write(out / "changes.tsv", delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp320, including histories for --audit")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
