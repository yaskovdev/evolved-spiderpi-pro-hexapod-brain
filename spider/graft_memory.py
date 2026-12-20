"""Saves a reflex brain with another one's memory (experiment 132): python -m spider.graft_memory BRAIN DONOR OUT
writes OUT/champion.npz, BRAIN's params with DONOR's forgetting params (the last planner2d.FORGET_PARAMETERS: how long
the memory holds a plate found dark, and how that wait grows with each miss there), and OUT/args.json (BRAIN's), which
`planner2d score` takes like any run; the launch goes to OUT/launches.txt. A pupil of the digest teacher has its --init's
memory, and its teacher drove with that memory in spider.distil; the teacher scored alone has its own brain's."""
import argparse
import math
import shutil
from pathlib import Path

import numpy as np

from spider import planner2d, provenance


def memory(params):
    """(regrow, growth): the wait (s) a plate found dark is held dark at first, and its growth exp(growth) a miss."""
    return 60 * float(np.logaddexp(0.0, params[-2])), float(params[-1])


def forgetting(path):
    """The brain's params, which must hold forgetting params."""
    brain = planner2d.settings(str(path), argparse.Namespace())
    params = np.load(path)["params"]
    if params.ndim != 1 or not planner2d.layout(params.size, brain.hidden, bool(brain.sense_charged))[2]:
        raise SystemExit(f"{path} is not one reflex with a memory that forgets (planner2d --forgetting)")
    return params


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain", help="the brain's champion.npz, with its args.json beside it")
    p.add_argument("donor", help="the champion.npz whose forgetting params to take")
    p.add_argument("out", help="the run directory to write")
    args = p.parse_args(argv)
    brain, donor = Path(args.brain), Path(args.donor)
    params, given = forgetting(brain), forgetting(donor)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    provenance.record(out)
    saved = dict(np.load(brain))
    saved["params"] = np.concatenate([params[:-planner2d.FORGET_PARAMETERS], given[-planner2d.FORGET_PARAMETERS:]])
    np.savez(out / "champion.npz", **saved)
    shutil.copy(brain.parent / "args.json", out / "args.json")
    (old, old_growth), (new, new_growth) = memory(params), memory(given)
    print(f"{out}: {brain} with the memory of {donor}: held dark {old:.1f} s x {math.exp(old_growth):.3f} a miss "
          f"(growth {old_growth:.4f}) -> {new:.1f} s x {math.exp(new_growth):.3f} (growth {new_growth:.4f})")


if __name__ == "__main__":
    main()
