"""Saves several reflex brains of one shape as one (experiment 237):
python -m spider.ensemble BRAIN... OUT
writes OUT/champion.npz, a reflex with all the brains' hidden units side by side, each seeing the senses and only its
own brain's hidden units, and its outputs before their tanh the mean of theirs; the forgetting params, if any, must be
the same in all and are kept. OUT/args.json is the first brain's with hidden the sum, which `planner2d score` and
`spider.deaths` take like any run; the launch goes to OUT/launches.txt."""
import argparse
import json
from pathlib import Path

import numpy as np

from spider import planner2d, provenance


def merged(brains, hidden, charged=0):
    """One params vector of the brains (params vectors of one layout, hidden units each), and its hidden units."""
    *has, units, _, sleep, _ = planner2d.layout(brains[0].size, hidden, charged)
    forget = planner2d.FORGET_PARAMETERS if has[2] else 0
    outputs = 3 + sleep
    k = brains[0].size - forget - outputs * (units + 1)
    inputs = k // units - units
    tails = [b[b.size - forget:] for b in brains]
    if forget and any(not np.array_equal(t, tails[0]) for t in tails):
        raise SystemExit("the brains' forgetting params differ: graft one memory into all first")
    n = len(brains)
    w_in = np.zeros((n * units, inputs + n * units))
    w_out = np.zeros((outputs, n * units + 1))
    for j, b in enumerate(brains):
        if b.size != brains[0].size:
            raise SystemExit("the brains differ in shape")
        wi = b[:k].reshape(units, inputs + units)
        wo = b[k:k + outputs * (units + 1)].reshape(outputs, units + 1)
        rows = slice(j * units, (j + 1) * units)
        w_in[rows, :inputs] = wi[:, :inputs]
        w_in[rows, inputs + j * units:inputs + (j + 1) * units] = wi[:, inputs:]
        w_out[:, 0] += wo[:, 0] / n
        w_out[:, 1 + j * units:1 + (j + 1) * units] = wo[:, 1:] / n
    return np.concatenate([w_in.ravel(), w_out.ravel(), tails[0][:forget]]).astype(brains[0].dtype), n * units


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                usage="python -m spider.ensemble BRAIN... OUT")
    p.add_argument("paths", nargs="+", metavar="PATH",
                   help="the BRAINs (champion.npz files with their args.json beside them) and OUT (the run directory)")
    args = p.parse_args(argv)
    if len(args.paths) < 3:
        p.error("give at least two BRAINs and OUT")
    paths, out = [Path(x) for x in args.paths[:-1]], Path(args.paths[-1])
    settings = [json.loads((x.parent / "args.json").read_text()) for x in paths]
    if any(s.get("hidden") != settings[0].get("hidden") or s.get("sense_charged") != settings[0].get("sense_charged")
           for s in settings):
        raise SystemExit("the brains' hidden units or senses differ")
    brain = planner2d.settings(str(paths[0]), argparse.Namespace())
    params, hidden = merged([np.load(x)["params"] for x in paths], brain.hidden, int(brain.sense_charged or 0))
    out.mkdir(parents=True, exist_ok=True)
    provenance.record(out)
    np.savez(out / "champion.npz", params=params)
    settings[0]["hidden"] = hidden
    (out / "args.json").write_text(json.dumps(settings[0], indent=2) + "\n")
    print(f"{out}: {len(paths)} brains of {brain.hidden} hidden units, {hidden} in all, {params.size} params")


if __name__ == "__main__":
    main()
