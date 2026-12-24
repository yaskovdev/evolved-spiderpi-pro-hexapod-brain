"""Saves a reflex brain with another memory (experiments 132, 133):
python -m spider.graft_memory BRAIN [DONOR] OUT [--hold S] [--factor F]
writes OUT/champion.npz, BRAIN's params with DONOR's forgetting params (the last planner2d.FORGET_PARAMETERS: how long
the memory holds a plate found dark, and how that wait grows with each miss there), or with BRAIN's own without DONOR;
--hold then sets that memory's first wait (a plate emptied, or found dark once) and --factor its growth a miss more,
the other kept. It writes OUT/args.json (BRAIN's) too, which `planner2d score` takes like any run; the launch goes to
OUT/launches.txt. A pupil of the digest teacher has its --init's memory, and its teacher drove with that memory in
spider.distil; the teacher scored alone has its own brain's."""
import argparse
import math
import shutil
from pathlib import Path

import numpy as np

from spider import planner2d, provenance


def memory(params):
    """(regrow, growth): a plate emptied or found dark m times in a row is held dark regrow * exp(growth * m) s."""
    return 60 * float(np.logaddexp(0.0, params[-2])), float(params[-1])


def forgetting_params(hold, factor):
    """memory's inverse: the forgetting params holding a plate hold s at its first miss, factor times longer a miss
    more."""
    if not (hold > 0 and factor > 0):
        raise SystemExit(f"the first wait ({hold} s) and its factor ({factor}) must be above 0")
    return np.array([math.log(math.expm1(hold / factor / 60)), math.log(factor)])


def forgetting(path):
    """The brain's params, which must hold forgetting params."""
    brain = planner2d.settings(str(path), argparse.Namespace())
    params = np.load(path)["params"]
    if params.ndim != 1 or not planner2d.layout(params.size, brain.hidden, int(brain.sense_charged or 0))[2]:
        raise SystemExit(f"{path} is not one reflex with a memory that forgets (planner2d --forgetting)")
    return params


def described(params):
    regrow, growth = memory(params)
    return f"{regrow * math.exp(growth):.0f} s at first, held dark {regrow:.1f} s x {math.exp(growth):.3f} a miss " \
           f"(growth {growth:.4f})"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                usage="python -m spider.graft_memory BRAIN [DONOR] OUT [--hold S] [--factor F]")
    p.add_argument("paths", nargs="+", metavar="PATH",
                   help="BRAIN (a champion.npz with its args.json beside it), DONOR (the champion.npz whose forgetting "
                        "params to take; BRAIN's own without it) and OUT (the run directory to write)")
    p.add_argument("--hold", type=float, help="the first wait (s): a plate emptied, or found dark once")
    p.add_argument("--factor", type=float, help="how many times longer the wait is a miss more")
    args = p.parse_args(argv)
    if len(args.paths) not in (2, 3):
        p.error("give BRAIN, OUT and maybe DONOR between them")
    if len(args.paths) == 2 and args.hold is None and args.factor is None:
        p.error("without DONOR, give --hold or --factor")
    brain, out = Path(args.paths[0]), Path(args.paths[-1])
    donor = Path(args.paths[1]) if len(args.paths) == 3 else None
    params = forgetting(brain)
    given = forgetting(donor)[-planner2d.FORGET_PARAMETERS:] if donor else params[-planner2d.FORGET_PARAMETERS:]
    if args.hold is not None or args.factor is not None:
        regrow, growth = memory(given)
        factor = math.exp(growth) if args.factor is None else args.factor
        given = forgetting_params(regrow * math.exp(growth) if args.hold is None else args.hold, factor)
    out.mkdir(parents=True, exist_ok=True)
    provenance.record(out)
    saved = dict(np.load(brain))
    saved["params"] = np.concatenate([params[:-planner2d.FORGET_PARAMETERS], given]).astype(params.dtype)
    np.savez(out / "champion.npz", **saved)
    shutil.copy(brain.parent / "args.json", out / "args.json")
    source = f"the memory of {donor}" if donor else "its own memory"
    if args.hold is not None or args.factor is not None:
        source += f" set to --hold {args.hold} --factor {args.factor}"
    print(f"{out}: {brain} with {source}: {described(params)} -> {described(saved['params'])}")


if __name__ == "__main__":
    main()
