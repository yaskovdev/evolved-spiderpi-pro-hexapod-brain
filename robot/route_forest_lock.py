"""Exp431. Verify all scoring leaves against the original paired walks, then freeze both forests."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import leg_trial


def audit(menus, forest, width):
    from robot import route_forest

    ids = sorted(set(menus.draws))
    rng = np.random.default_rng(431)
    sizes, sums = np.zeros_like(forest.size), np.zeros_like(forest.totals)
    for tree in range(route_forest.TREES):
        order = rng.permutation(ids)
        scoring = set(order[len(ids) // 2:])
        for i, draw in enumerate(menus.draws):
            if draw not in scoring:
                continue
            for side, x in enumerate(menus.observed[i]):
                if not np.isfinite(x[0]):
                    continue
                node = 0
                while forest.feature[tree, node] != -1:
                    k = forest.feature[tree, node]
                    if not 0 <= k < width:
                        raise ValueError("unavailable question")
                    node = 2 * node + (1 if x[k] <= forest.cut[tree, node] else 2)
                y = menus.outcomes[i, side]
                partner = menus.outcomes[i, 1 - side]
                sizes[tree, node] += 1
                values = sums[tree, node]
                values[:, 0] += (y[:, 0] == 1) & (partner[:, 0] == 1)
                values[:, 1] -= y[:, 1]
                values[:, 2] += y[:, 0]
                values[:, 3] -= y[:, 2]
    if not np.array_equal(sizes, forest.size) or not np.array_equal(sums, forest.totals):
        raise ValueError("leaf differs from held-out walks")


def pack(rules, forests):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(ZipInfo("exp431/rules.tsv"), rules, compress_type=ZIP_DEFLATED)
        for name, forest in forests.items():
            arrays = BytesIO()
            np.savez(arrays, **vars(forest))
            archive.writestr(ZipInfo(f"exp431/{name}.npz"), arrays.getvalue(), compress_type=ZIP_DEFLATED)
    return data.getvalue()


def policies(path):
    from robot import paired_question as policy, route_forest

    with ZipFile(path) as archive:
        locked = policy.read(ZipPath(archive, "exp431/rules.tsv"))
        rules = {k: policy.Rule(k, "", None, "gain", "") for k in policy.REACTIVE}
        rules.update({k: locked[k] for k in ("pair", "point", "flat")})
        forests = {}
        for name in ("forest", "plan"):
            with np.load(BytesIO(archive.read(f"exp431/{name}.npz"))) as arrays:
                forests[name] = route_forest.Forest(**arrays)
        for method in route_forest.METHODS:
            rules[method] = route_forest.Rule(method, forests["plan" if method == "plan" else "forest"])
    return rules


def lock(directory, source, survey, baseline, out, *, verify):
    leg_trial.controller(directory)
    from robot import paired_question as policy, paired_question_audit, paired_question_lock, route_forest

    training = paired_question_lock.training(directory, source, survey)
    with ZipFile(baseline) as archive:
        rules = policy.read(ZipPath(archive, "exp430/rules.tsv"))
        paired_question_audit.verify(training, rules)
        raw = archive.read("exp430/rules.tsv")
    menus = training["retry"]
    forests = {}
    for name, width in (("forest", len(policy.QUESTIONS)), ("plan", route_forest.PLAN)):
        forest = forests[name] = route_forest.fit(menus, width)
        audit(menus, forest, width)
        print(name, len(forest.size), "trees,", np.count_nonzero(forest.size), "verified leaves", flush=True)
    data = pack(raw, forests)
    if not verify:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(data)
    if out.read_bytes() != data:
        raise ValueError("retrained forests do not match")
    loaded = policies(out)
    if any(loaded[k] != rules[k] for k in ("pair", "point", "flat")):
        raise ValueError("changed reference rule")
    for name in forests:
        audit(menus, loaded[name].forest, len(policy.QUESTIONS) if name == "forest" else route_forest.PLAN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    lock(args.directory, args.source, args.survey, args.baseline, args.out, verify=args.verify)
