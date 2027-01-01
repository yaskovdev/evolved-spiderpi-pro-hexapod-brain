"""Exp434. Fit the four exceptions from the published exp431 decisions and outcomes."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

TRAIN = "36d571c9bfe6f4f5f81c8b6d30f5dd1342313aea28d984d7a8634cc04d03bb39"
FORESTS = "0a4957abd6c4a333e62767974c55caaebe42b46ab9719b5816cfd2dd7ed12bea"
CONTROLS = ("reveal", "retry", "pair", "flat", "forest", "solo")
FROZEN = "exp434-frozen.zip"


def checked(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("not the published exp431 archive")
    return data


def training(source):
    from robot import paired_question, route_fallback, route_forest_trial

    with ZipFile(BytesIO(checked(source.read_bytes(), TRAIN))) as z:
        with TextIOWrapper(z.open("exp431/main/returns.tsv")) as f:
            rows = {(int(r["seed"]), r["room"], r["layout"], r["arm"]): r for r in csv.DictReader(f, delimiter="\t")}
    shape = len(route_forest_trial.SEEDS), 4, 2
    x = np.full((*shape, len(paired_question.QUESTIONS)), np.nan)
    changes = np.zeros((*shape, len(route_fallback.DELEGATES), 4), dtype=np.int64)

    def outcomes(r):
        return np.array([-int(r["touch"]), int(r["hit"]), int(r["clean"]), -round(float(r["contact_s"]) * 1000)])

    for i, g, j in np.ndindex(shape):
        stream = ("native", "block")[g % 2]
        key = route_forest_trial.SEEDS[i], ("gate", "centre")[g // 2], ("left", "right")[j] + "-" + stream
        ref = rows[*key, "retry"]
        if ref["inputs"]:
            x[i, g, j] = [float.fromhex(s) for s in ref["features"].split(",")]
        for k, name in enumerate(route_fallback.DELEGATES):
            r = rows[*key, name]
            if any(r[f] != ref[f] for f in ("schedule", "tick", "inputs", "leave", "features")):
                raise ValueError("different approach before the choice")
            changes[i, g, j, k] = outcomes(r) - outcomes(ref)
    if np.isfinite(x[..., 0]).sum() != 898:
        raise ValueError("wrong training population")
    return x, changes


def pack(best, forests):
    rules = {name: dict(score=score, **asdict(condition)) for name, (score, condition) in best.items()}
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr(ZipInfo("exp434/exp431-frozen.zip"), checked(forests, FORESTS))
        z.writestr(ZipInfo("exp434/rules.json"), json.dumps(rules, allow_nan=False, indent=2) + "\n")
    return data.getvalue()


def policies(path, *, switches=True):
    from robot import route_fallback, route_forest_lock

    with ZipFile(path) as z:
        original = route_forest_lock.policies(BytesIO(checked(z.read("exp434/exp431-frozen.zip"), FORESTS)))
        fixed = json.loads(z.read("exp434/rules.json"))
    rules = {name: original[name] for name in CONTROLS}
    if switches:
        if tuple(fixed) != route_fallback.METHODS:
            raise ValueError("missing or reordered exception")
        for name, record in fixed.items():
            delegate = record["delegate"]
            tests = tuple(route_fallback.Test(**t) for t in record["tests"])
            if delegate not in ("retry", *route_fallback.DELEGATES) or len(tests) > 2:
                raise ValueError("invalid exception")
            rules[name] = route_fallback.Rule(route_fallback.Condition(delegate, tests), original[delegate])
    return rules


def lock(source, forests, out, *, verify):
    from robot import route_fallback

    best = route_fallback.fit(*training(source))
    data = pack(best, forests.read_bytes())
    if not verify:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(data)
    if out.read_bytes() != data:
        raise ValueError("different fitted conditions")
    loaded = policies(out)
    for name, (score, condition) in best.items():
        if loaded[name].condition != condition:
            raise ValueError("condition changed during loading")
        print(name, score, condition)
    print(sha256(data).hexdigest(), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("forests", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    lock(args.source, args.forests, args.out, verify=args.verify)
