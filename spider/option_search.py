"""
The cheap control of the learned world model's step 1 (Dreamer in the flat world): a search over the options
(spider/options.py) with a model written by hand, not learnt. Each time a robot asks, every option it could take is
priced by what the hand's model expects it to bring: a walk takes the way's length at full speed and drains as a walk
does (forage2d.DRAIN forward), lying drains forage2d.LYING_DRAIN, a plate the memory holds lit gives LIT_GAIN, one it
holds dark gives what it holds as it relights (REAPPEAR of its reserve) once the memory's wait is over, and the frontier
is a plate not yet found, FRONTIER_GAIN, a charger's square side (--charger-area) beyond it. A gain is worth less the
later it comes (halved every HALF_LIFE s), and no walk is taken that would leave less than RESERVE in the battery
(lying at a dark plate is never worse than lying elsewhere, the memory's wait being a guess). The best option is
taken, and lying where it is when none is worth anything; the teacher's rules are none of it.

    python -m spider.option_search runs/exp93-memory/champion.npz <score's flags> --seconds 1800

evaluate runs any policy (options, ask, vector, picture -> p, t) on score's arenas, as score would.
"""
import argparse
import math
import time

import numpy as np

from spider import forage2d, world2d
from spider.options import Options
from spider.steps import Steps, score_args, score_seeds

LIT_GAIN = 0.4
FRONTIER_GAIN = 0.2
HALF_LIFE = 900.0
RESERVE = 0.1
# A walk takes WALK_SLOW times its way's length at full speed, and WALK_TURN s more (turning, docking).
WALK_SLOW, WALK_TURN = 1.3, 5.0
# Lying where it is, it asks again after HERE_STAY s.
HERE_STAY = 60.0


class HandSearch:
    """The hand's model's search, its settings as the module's."""

    def __init__(self, lit_gain=LIT_GAIN, frontier_gain=FRONTIER_GAIN, half_life=HALF_LIFE, reserve=RESERVE):
        self.lit_gain, self.frontier_gain = lit_gain, frontier_gain
        self.half_life, self.reserve = half_life, reserve

    def __call__(self, options, ask, vector, picture):
        args, m = options.args, options.map
        now = float(options.senses["time"])
        walk_drain = (1.0 + forage2d.DRAIN[1]) / args.life
        lie_drain = forage2d.LYING_DRAIN / args.life
        relit = forage2d.REAPPEAR * (args.reserve if args.reserve is not None else 1.0)
        beyond = math.sqrt(args.charger_area or 12.0)
        p, t = np.zeros((len(ask), 2)), np.zeros(len(ask))
        for q, r in enumerate(ask):
            battery = float(vector[q, 0])
            seconds = lambda length: WALK_SLOW * length / world2d.FORWARD + WALK_TURN
            # A walk is priced at what it drains above lying.
            cost = lambda w: w * (walk_drain - lie_drain)
            safe = lambda w: battery - w * walk_drain > self.reserve
            worth = lambda gain, delay: gain * 0.5 ** (delay / self.half_life)
            best, choice = 0.0, (m.pos[r].copy(), HERE_STAY)
            for s in np.flatnonzero(m.known[r][:8]):
                at = 15 + 8 * s
                w = seconds(float(vector[q, at + 6]) * 20.0)
                if not safe(w):
                    continue
                wait = max(float(m.until[r, s]) - now - w, 0.0)
                gain = self.lit_gain if vector[q, at + 3] > 0 else relit
                value = worth(gain, w + wait) - cost(w)
                if value > best:
                    best, choice = value, (m.food[r, s, :2].copy(), min(600.0, wait + 600.0))
            if vector[q, 10] > 0:
                length = float(vector[q, 13]) * 20.0
                w = seconds(length + beyond)
                if safe(seconds(length) + w):
                    value = worth(self.frontier_gain, w) - cost(w)
                    if value > best:
                        best, choice = value, (m.pos[r] + vector[q, 11:13] * 10.0, 0.0)
            p[q], t[q] = choice
        return p, t


def episode(policy, args, seeds, robust=False, model=None):
    """One episode of policy's robots in seeds' arenas: (fitness, stats, lived s, options taken a robot)."""
    options = Options(Steps(args, seeds, robust=robust, stats=True, model=model))
    ask, _ = options.reset()
    lived = np.full(len(seeds), float(args.seconds))
    taken = 0
    while True:
        vector, picture = options.observe(ask)
        p, t = policy(options, ask, vector, picture)
        options.give(ask, p, t)
        taken += len(ask)
        ask, _, last, terminal = options.run()
        died = last & terminal
        lived[died] = np.minimum(lived[died], float(options.senses["time"]))
        if options.done:
            break
    steps = options.steps
    return steps.fitness, steps.stats, lived, taken / len(seeds)


def evaluate(policy, args, robust=False, model=None):
    """policy on score's arenas (its batches), in the world robust or nominal: each arena's fitness, stats and lived
    s."""
    parts = [episode(policy, args, seeds, robust, model) for seeds in score_seeds(args)]
    fitness = np.concatenate([part[0] for part in parts])
    stats = {key: np.concatenate([np.ravel(part[1][key]) for part in parts]) for key in parts[0][1]}
    lived = np.concatenate([part[2] for part in parts])
    stats["options"] = np.array([part[3] for part in parts for _ in range(len(part[0]))])
    return fitness, stats, lived


def report(name, fitness, stats, lived, seconds):
    e = lambda a: a.std() / np.sqrt(a.size)
    print(f"{name:8} test {fitness.mean():.3f} ± {e(fitness):.3f}: lived {lived.mean():.0f} s of {seconds:.0f} (the "
          f"whole time in {np.mean(lived >= seconds - 1) * 100:.0f} % of episodes), touched "
          f"{stats['contact_awake'].mean():.2f} s awake ({stats['blows'].mean():.1f} blows, weighing "
          f"{stats['hits'].mean():.2f}); awake {stats['awake'].mean():.0f} s, asleep {stats['asleep'].mean():.0f} s in "
          f"{stats['sleeps'].mean():.1f} sleeps; {stats['options'].mean():.1f} options; energy: took "
          f"{stats['taken'].mean():.3f}, spent {stats['spent'].mean():.3f}, battery {stats['start'].mean():.3f} to "
          f"{stats['end'].mean():.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--lit-gain", type=float, default=LIT_GAIN)
    parser.add_argument("--frontier-gain", type=float, default=FRONTIER_GAIN)
    parser.add_argument("--half-life", type=float, default=HALF_LIFE)
    parser.add_argument("--reserve-left", type=float, default=RESERVE)
    parser.add_argument("--worlds", default="nominal,robust")
    ours, rest = parser.parse_known_args()
    args = score_args(rest)
    policy = HandSearch(ours.lit_gain, ours.frontier_gain, ours.half_life, ours.reserve_left)
    for world in ours.worlds.split(","):
        began = time.time()
        fitness, stats, lived = evaluate(policy, args, robust=world == "robust")
        report(world, fitness, stats, lived, args.seconds)
        print(f"         ({time.time() - began:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
