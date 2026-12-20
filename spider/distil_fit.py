"""
How well a distilled pupil copies its teacher, by what the robot is doing (experiment 123). Records episodes as
distil's rounds do, from each run's own args.json: once with the teacher driving every robot and once with the pupil
driving every robot (the teacher still says what it would do). Then prints, for awake decisions and for asleep ones
charging and not, their share of all decisions, the share with every command within 0.1 of the teacher's (distil's
fit), the share where the pupil asks for the sleep the teacher asks for (the fourth output's sign), and how often it
asks for none where the teacher asks for it (asleep: gets up where the teacher lies on) and the other way round. A
pupil that copies well but asleep and not charging copies a teacher whose rule there reads what the pupil does not
sense (as the waiting teacher's "charged since it lay down", experiment 123). So the asleep and not charging
decisions are split again by whether the plate has charged the robot since it lay down (rebuilt from the asleep and
charging inputs, as the teacher keeps it): a pupil with --sense-charged senses it (experiment 126).

  SPIDER_FLAT=worlds/train python -m spider.distil_fit runs/exp123-PWK-s1 runs/exp118-PX-s1 [--episodes 32]

SPIDER_FLAT must be the one the runs were distilled with (their launches.txt): the map's extent is set at import.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from spider import distil, planner2d


def commands(params, x, inputs, hidden, outputs):
    """The pupil's commands (robots x decisions x outputs) on these inputs, run from the start with its own hidden
    state, as distil.fit."""
    w_in, w_out = (torch.tensor(w, dtype=torch.float32) for w in distil.unpack(params, inputs, hidden, outputs))
    x = torch.tensor(x)
    state, out = torch.zeros(len(x), hidden), []
    with torch.no_grad():
        for s in range(x.shape[1]):
            state = torch.tanh(torch.cat([x[:, s], state], -1) @ w_in.T)
            out.append(torch.tanh(torch.cat([torch.ones(len(x), 1), state], -1) @ w_out.T))
    return torch.stack(out, 1).numpy()


def since(asleep, charging):
    """Whether the plate has charged the robot since it lay down, at each decision (robots x decisions, from the
    episode's start): as the waiting teacher's state[9] (fast_reflex.teach) and a pupil's --sense-charged."""
    out, held = np.zeros(asleep.shape, bool), np.zeros(len(asleep), bool)
    for s in range(asleep.shape[1]):
        held = asleep[:, s] & (charging[:, s] | held)
        out[:, s] = held
    return out


def report(name, x, y, m, out, at_sleep):
    asleep, charging = x[..., at_sleep] > 0, x[..., at_sleep + 1] > 0
    charged = since(asleep, charging)
    close = np.abs(out - y).max(-1) < 0.1
    pupil, teacher = out[..., 3] > 0, y[..., 3] > 0
    total = max(m.sum(), 1)
    for label, where in (("awake", ~asleep), ("asleep, charging", asleep & charging),
                         ("asleep, not charging", asleep & ~charging),
                         ("  after a charge", asleep & ~charging & charged),
                         ("  before any charge", asleep & ~charging & ~charged)):
        w = where & m
        n = max(w.sum(), 1)
        print(f"  {name:<14} {label:<21} {w.sum() / total:6.1%} of decisions: within 0.1 {(close & w).sum() / n:.3f}, "
              f"sleep as the teacher {((pupil == teacher) & w).sum() / n:.3f}, none where it sleeps "
              f"{(~pupil & teacher & w).sum() / n:.3f}, sleeps where it does not {(pupil & ~teacher & w).sum() / n:.3f}",
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="distil runs (with --sleep), each with its args.json and params")
    p.add_argument("--params", default="champion.npz", help="the pupil's params in each run")
    p.add_argument("--episodes", type=int, default=32, help="episodes for each driver")
    p.add_argument("--seconds", type=float, help="instead of the runs' episode length (a quick check)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    import numba
    numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    flat = os.environ.get("SPIDER_FLAT")
    for run in map(Path, a.runs):
        launches = run / "launches.txt"
        launched = re.findall(r"SPIDER_FLAT=(\S+)", launches.read_text()) if launches.exists() else []
        if launched and launched[-1] != flat:
            p.error(f"{run} was distilled with SPIDER_FLAT={launched[-1]}, not {flat}")
        args = argparse.Namespace(**json.loads((run / "args.json").read_text()))
        if not args.sleep:
            p.error(f"{run} has no sleep output to split by")
        args.processes = 1
        if a.seconds:
            args.seconds = a.seconds
        params = np.load(run / a.params)["params"]
        model = planner2d.Model(args.model)
        rules = (np.zeros(planner2d.RULES) if args.teacher == "hand"
                 else np.zeros(0) if args.teacher in ("oracle", "oracle-seen", "digest")
                 else np.load(args.teacher)["params"])
        at_sleep = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS +
                    planner2d.NEAR_INPUTS * args.near_plate)
        inputs = (at_sleep + planner2d.SLEEP_INPUTS +
                  planner2d.KNOWN_INPUTS * bool(getattr(args, "plates_known", False)) +
                  planner2d.CHARGED_INPUTS * bool(getattr(args, "sense_charged", False)))
        seeds = np.random.default_rng(a.seed).integers(0, 2 ** 31, a.episodes).tolist()
        print(f"{run} ({a.params}; {a.episodes} episodes of {args.seconds:.0f} s for each driver)", flush=True)
        for name, share in (("teacher drives", 1.0), ("pupil drives", 0.0)):
            x, _, y, m = distil.episodes(model, params, rules, seeds, share, args, np.random.default_rng(a.seed))
            report(name, x, y, m, commands(params, x, inputs, args.hidden, 3 + args.sleep), at_sleep)


if __name__ == "__main__":
    main()
