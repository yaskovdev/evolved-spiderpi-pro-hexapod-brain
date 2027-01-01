"""
Teaches the reflex (planner2d's reflex with memory, frontier and way) the hand-written rules' behaviour by gradient
descent, so that evolution can start from a careful brain instead of from scratch (experiment 25).

DAgger (Ross et al. 2011): every round, robots run whole episodes; in each a coin with the rules' share decides whether
the rules or the pupil (the network) drives the robot, but the rules always say what they would do. The network's
inputs and the rules' commands are kept from every round, and the network is trained on all of them: so it also learns
what to do where its own mistakes take it, which copying the rules' episodes alone (behavioural cloning, the first
round) would never show it. The rules' share halves every round.

  python -m spider.distil --teacher hand --alone --gap 1 --life 600 --run runs/NAME

With --like RUN the world (and the pupil's senses, hidden units and forgetting) are those RUN (planner2d evolve's) was
evolved in, from its args.json, so the pupil learns in exactly the world it will then be evolved in; the flags given
override them. The world comes from planner2d.run, as evolve's and score's. With --teacher digest the teacher reads
only the pupil's own inputs and memory (fast_reflex.teach, issue 42): its forgetting params are the pupil's (--init).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from spider.seeds import TRAIN_END
from spider import fast_reflex, forage2d, oracle, planner2d, provenance, world2d
from spider.fast_reflex import FastReflex
from spider.world2d import TEST_SEEDS


# What --like does not take from the run: the run's own bookkeeping and evolution's settings.
LOCAL = {"command", "run", "init", "seed", "threads", "torch_threads", "episodes", "generations", "population", "sigma",
         "device", "agent", "model"}


class Recorder:
    """A pupil (FastReflex with the rules) that keeps, every decision, the network's inputs and hidden state before it,
    the rules' command, and whether the command counts (alive and not overheated: then any command is zero); and how
    many plates its memory knows after it (known, for distil_fit's spells exploring)."""

    def __init__(self, pupil, oracle=None):
        self.pupil, self.copies, self.life, self.oracle = pupil, pupil.copies, pupil.life, oracle
        self.x, self.h, self.y, self.m, self.k = [], [], [], [], []

    def __call__(self, o):
        h = self.pupil.h.copy()
        if self.oracle is not None:
            self.pupil.taught[:] = self.oracle(o)
        command = self.pupil(o)
        self.x.append(self.pupil.sensed.astype(np.float32))
        self.h.append(h.astype(np.float32))
        self.y.append(self.pupil.taught.astype(np.float32))
        self.m.append(np.asarray(o["alive"]) & ~np.asarray(o["overheated"]))
        self.k.append(self.pupil.known.sum(axis=1).astype(np.int16))
        return command

    def data(self):
        """Robots x decisions x ... arrays."""
        return tuple(np.stack(v, 1) for v in (self.x, self.h, self.y, self.m))


def episodes(model, params, rules, seeds, share, args, rng, known=False):
    """Recorder's data (robots x decisions x ...: inputs, hidden state, the rules' command, counts) of the seeds'
    episodes, a share of them driven by the rules; known: also the plates known after each decision."""
    digest = args.teacher == "digest"
    if digest:
        pupil = planner2d.reflex_of(model, np.repeat(params[None], len(seeds), 0), 1, args, teach=True)
    else:
        pupil = FastReflex(model, np.repeat(params[None], len(seeds), 0), 1, args.life,
                           rules=np.repeat(rules[None], len(seeds), 0), hidden=args.hidden,
                           occlude=bool(getattr(args, "occlude", False)), cone=bool(getattr(args, "sonar_cone", False)),
                           charged=int(getattr(args, "sense_charged", False) or 0),
                           depth=float(getattr(args, "occlude_depth", 0.0) or 0.0),
                           known=bool(getattr(args, "occlude_known", False)),
                           through=float(getattr(args, "occlude_wall", 0.0) or 0.0),
                           camera_margin=float(getattr(args, "camera_margin", 0.0) or 0.0),
                           look_near=bool(getattr(args, "look_near", False)),
                           look_reach=getattr(args, "look_reach", None), pan=getattr(args, "pan", None))
    pupil.lead[:] = rng.random(len(seeds)) < share
    recorder = Recorder(pupil, oracle.Oracle(seen_only=args.teacher == "oracle-seen", sleep=args.sleep)
                        if args.teacher in ("oracle", "oracle-seen") else None)
    if args.like:
        planner2d.run(model, None, seeds, args, robust=args.robust, agent=recorder)
    else:
        forage2d.run(None, 0, seeds, robust=args.robust, regrow=args.regrow, margin=args.margin, foods=args.foods,
                     heat=args.heat, life=args.life, sleep=args.sleep,
                     delay=forage2d.SIT if args.delay is None else args.delay, seconds=args.seconds, agent=recorder,
                     changing=args.changing, gap=args.gap or forage2d.BARRIER_GAP,
                     dock_out=args.dock_out or forage2d.DOCK, plate_clear=args.plate_clear,
                     area=getattr(args, "charger_area", None), touch_awake=bool(getattr(args, "touch_awake", False)),
                     **dict(zip(("pad", "still", "charge"), planner2d.docking(args, 1.0))))
    return recorder.data() + ((np.stack(recorder.k, 1),) if known else ())


def shared(model, params, rules, seeds, share, args, rng):
    """episodes, the seeds split among args.processes processes (the oracles' Python is single-threaded)."""
    n = min(args.processes, len(seeds))
    if n <= 1:
        return episodes(model, params, rules, seeds, share, args, rng)
    chunks = np.array_split(np.asarray(seeds), n)
    parts = pool(args).starmap(episodes, [(model, params, rules, c.tolist(), share, args,
                                           np.random.default_rng(rng.integers(2 ** 63))) for c in chunks])
    return tuple(np.concatenate([part[i] for part in parts]) for i in range(4))


_pool = None


def pool(args):
    """One pool of args.processes for the whole run, spawned, not forked: numba's OpenMP threads (Linux) do not survive
    a fork, the workers die and the pool waits for ever. Each worker gets args.threads numba threads."""
    global _pool
    if _pool is None:
        import multiprocessing
        import os
        os.environ["NUMBA_NUM_THREADS"] = str(args.threads)
        _pool = multiprocessing.get_context("spawn").Pool(args.processes)
    return _pool


def unpack(params, inputs, hidden, outputs=3):
    k = hidden * (inputs + hidden)
    return (params[:k].reshape(hidden, inputs + hidden),
            params[k:k + outputs * (hidden + 1)].reshape(outputs, hidden + 1))


def window_loss(w_in, w_out, x, h, y, m, taught, fused=False):
    """The squared error of the taught commands y over windows x (windows x decisions x inputs) from the hidden states
    h the network had at their starts, each decision's weighted by m: the network run decision by decision, or with
    fused by torch's own bias-free tanh RNN (nn.RNN's kernel) over each window in one call, the same but for float
    rounding and about twice as fast (2.5 times on pc2). On the same data its weights land 30 times closer to the
    loop's than another shuffle's, and over six seeds its pupils die as the loop's do (exp208; issue 61)."""
    inputs = x.shape[-1]
    if fused:
        # rnn_tanh(input, hx, weights, has_biases, layers, dropout, train, bidirectional, batch_first)
        states = torch.rnn_tanh(x, h[None], [w_in[:, :inputs], w_in[:, inputs:]], False, 1, 0.0, True, False, True)[0]
        out = torch.tanh(states @ w_out[:, 1:].T + w_out[:, 0])
        return (((out - y) ** 2 * taught).sum(-1) * m).sum()
    state, loss = h, 0.0
    for s in range(x.shape[1]):
        state = torch.tanh(torch.cat([x[:, s], state], -1) @ w_in.T)
        out = torch.tanh(torch.cat([torch.ones(len(x), 1), state], -1) @ w_out.T)
        loss = loss + (((out - y[:, s]) ** 2 * taught[:, s]).sum(-1) * m[:, s]).sum()
    return loss


# A decision at a wall (--wall-weight): an echo nearer than WALL_NEAR (m; twice fast_reflex.TOO_NEAR, where the teacher
# backs off) or the map's danger at a side (planner2d's x[13:17]) at least WALL_DANGER (a cell seen occupied once).
WALL_NEAR = 2 * fast_reflex.TOO_NEAR
WALL_DANGER = 0.5


def train(params, data, inputs, args):
    """Fits the network to the rules' commands: truncated back-propagation through time over windows of args.window
    decisions, each starting from the hidden state the network had there."""
    w_in, w_out = (torch.tensor(w, dtype=torch.float32, requires_grad=True)
                   for w in unpack(params, inputs, args.hidden, 3 + args.sleep))
    x, h, y, m = (torch.tensor(np.concatenate([d[i] for d in data])) for i in range(4))
    counted = m
    t = x.shape[1] // args.window * args.window
    windows = lambda a: a[:, :t].reshape(a.shape[0] * (t // args.window), args.window, *a.shape[2:])
    # Decisions within 1 m of the remembered plate (x[8] any food, x[9] its distance/4) weigh args.plate_weight times
    # as much: the steps that keep the robot off the wall there are rare among the plain walking.
    m = m.float() * (1 + (args.plate_weight - 1) * ((x[..., 8] > 0) & (x[..., 9] < 0.25)).float())
    # The awake ones within NEAR_DOCK of it (the teacher's docking, about 2 % of the decisions, where the pupil stands
    # past its plate) weigh args.dock_weight times as much again (experiment 161).
    at_sleep = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS +
                planner2d.NEAR_INPUTS * args.near_plate)
    if getattr(args, "dock_weight", 1.0) != 1.0:
        docking = (x[..., at_sleep] <= 0) & (x[..., 8] > 0) & (x[..., 9] < fast_reflex.NEAR_DOCK / 4)
        m = m * (1 + (args.dock_weight - 1) * docking.float())
    # The awake ones at a wall (an echo within WALL_NEAR, or the map's danger at a side at least WALL_DANGER: an
    # obstacle about 0.1 m off its body) weigh args.wall_weight times as much again: the pupil, rarely shown how to leave
    # a wall, pushes on against one until its battery runs out (experiment 233).
    if getattr(args, "wall_weight", 1.0) != 1.0:
        wall = (x[..., at_sleep] <= 0) & ((x[..., 1] * world2d.SONAR_MAX < WALL_NEAR) |
                                          (x[..., 13:17].amax(-1) >= WALL_DANGER))
        print(f"  at a wall: {(wall & counted).sum().item() / max(counted.sum().item(), 1):.4f} of the decisions",
              flush=True)
        m = m * (1 + (args.wall_weight - 1) * wall.float())
    # Where the robot is awake and its teacher lies down, the robot does not move whatever the motion commands
    # (fast_reflex zeroes them), so with --skip-lying-motion they are not taught there: the nothing its teacher commands
    # there borders its sliding onto the plate just outside (experiment 159).
    taught = torch.ones_like(y)
    if getattr(args, "skip_lying_motion", False):
        taught[..., :3] *= 1 - ((x[..., at_sleep] <= 0) & (y[..., 3] > 0)).float()[..., None]
    # Sensing itself asleep (lying, or getting up: forage2d), the robot does not move either, but for the last decision
    # of getting up (the next one senses it awake), so with --skip-asleep-motion the motion is not taught there: the
    # nothing its teacher commands while it lies, most of its life, no longer pulls the motion it learns (experiment 162).
    if getattr(args, "skip_asleep_motion", False):
        asleep = x[..., at_sleep] > 0
        rising = torch.zeros_like(asleep)
        rising[:, :-1] = asleep[:, :-1] & ~asleep[:, 1:]
        taught[..., :3] *= (~asleep | rising).float()[..., None]
    # Getting up, the robot senses itself asleep for the decisions its WAKE s take, the last before it senses itself
    # awake, and its wish to lie is not obeyed then (forage2d); so with --skip-rising-sleep the sleep is not taught
    # there. There the teacher that called to get up as a charge stopped says "lie on", as in its waits, with nearly the
    # stop's inputs: two calls to lie on against each call to get up (experiments 131 and 185).
    if getattr(args, "skip_rising_sleep", False):
        asleep, woken = x[..., at_sleep] > 0, (x[..., at_sleep] <= 0) & counted
        rising = torch.zeros_like(asleep)
        for k in range(1, round(forage2d.WAKE / world2d.DECIDE) + 1):
            rising[:, :-k] |= asleep[:, :-k] & woken[:, k:]
        taught[..., 3] *= (~rising).float()
    x, y, m, taught = windows(x), windows(y), windows(m), windows(taught)
    h = h[:, :t:args.window].reshape(-1, args.hidden)
    keep = m.sum(1) > 0
    x, y, m, h, taught = x[keep], y[keep], m[keep], h[keep], taught[keep]
    optimiser = torch.optim.Adam([w_in, w_out], lr=args.lr)
    fused = getattr(args, "fused_rnn", False)
    for epoch in range(args.epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for b in range(0, len(x), args.batch):
            i = order[b:b + args.batch]
            loss = window_loss(w_in, w_out, x[i], h[i], y[i], m[i], taught[i], fused) / m[i].sum().clamp(min=1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(i)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch}: loss {total / len(x):.4f}", flush=True)
    forget = params[len(params) - planner2d.FORGET_PARAMETERS * args.forgetting:] if args.forgetting else []
    return np.concatenate([w_in.detach().numpy().ravel(), w_out.detach().numpy().ravel(), forget])


def fit(params, data, inputs, args):
    """How well the network copies the rules on these episodes, run from the start with its own hidden state: the mean
    squared error per decision and the share of decisions with every command within 0.1 of the rules'."""
    w_in, w_out = (torch.tensor(w, dtype=torch.float32) for w in unpack(params, inputs, args.hidden, 3 + args.sleep))
    x, _, y, m = (torch.tensor(np.concatenate([d[i] for d in data])) for i in range(4))
    state, error, close = torch.zeros(len(x), args.hidden), 0.0, 0.0
    with torch.no_grad():
        for s in range(x.shape[1]):
            state = torch.tanh(torch.cat([x[:, s], state], -1) @ w_in.T)
            out = torch.tanh(torch.cat([torch.ones(len(x), 1), state], -1) @ w_out.T)
            error += (((out - y[:, s]) ** 2).sum(-1) * m[:, s]).sum().item()
            close += (((out - y[:, s]).abs().max(-1).values < 0.1) & m[:, s]).sum().item()
    n = max(m.sum().item(), 1)
    return error / n, close / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="hand", help="the rules: 'hand' (untuned), a hand agent's champion.npz, 'oracle' (spider.oracle, "
                                                     "which knows the world; experiment 50), 'oracle-seen' (it "
                                                     "goes only to tags it has seen; 52) or 'digest' "
                                                     "(fast_reflex.teach, which reads the pupil's own inputs and "
                                                     "memory: issue 42, experiment 93; with --near-plate and --sleep)")
    p.add_argument("--init", help="the pupil's starting params (a reflex champion.npz with frontier and way; more "
                                  "--hidden units than it has start with zero weights); default small random weights")
    p.add_argument("--hidden", type=int, default=planner2d.REFLEX_HIDDEN, help="the pupil's hidden units")
    p.add_argument("--sonar-cone", action="store_true",
                   help="the pupil's map (the digest teacher's too) takes the sonar by its cone (planner2d evolve's)")
    p.add_argument("--model", default="gaits/self-model1.npz")
    p.add_argument("--know-chargers", type=float, help="with --like: the chance each charger is known from the start "
                                                       "(planner2d evolve's; default: the run's)")
    p.add_argument("--wall-cost", type=int, help="the way's wall cost (planner2d evolve's; the digest teacher and pupil)")
    p.add_argument("--dark-after", type=int, help="the misses in a row that hold a plate dark (planner2d evolve's)")
    p.add_argument("--dark-when-emptied", action="store_true", default=None,
                   help="the memory holds a plate dark once its charge stops (planner2d evolve's)")
    p.add_argument("--way-margin", type=int, help="the way's margin round an obstacle, in cells (planner2d evolve's)")
    p.add_argument("--unknown-cost", type=int, help="a step of the way into an unseen cell, in free steps (planner2d "
                                                    "evolve's)")
    p.add_argument("--teach-explore", type=float, help="the digest teacher explores above this battery "
                                                       "(planner2d score's; default: it never does)")
    p.add_argument("--teach-explore-until", type=float, help="the plates the digest teacher must know to stop "
                                                             "exploring (planner2d score's; default: never)")
    p.add_argument("--teach-explore-fed", type=float, help="the digest teacher's second explore battery (planner2d "
                                                           "score's; default: none)")
    p.add_argument("--teach-explore-fed-until", type=float, help="the plates that stop the digest teacher's second "
                                                                 "exploring (planner2d score's; default: never)")
    p.add_argument("--teach-wait", type=float, help="the battery above which the digest teacher waits on a plate for "
                                                    "it to relight (planner2d score's; default: never)")
    p.add_argument("--teach-wait-far", type=float, metavar="BATTERY",
                   help="the battery above which the digest teacher waits so when the plate it would get up for lies "
                        "4 m or farther along its way (planner2d score's; experiment 183; default: --teach-wait's)")
    p.add_argument("--teach-lie-within", type=float, metavar="METRES",
                   help="how near the centre it believes a plate's the digest teacher must be to lie down on it "
                        "(planner2d score's; experiment 248; default: fast_reflex.ON_PLATE)")
    p.add_argument("--dark-lying", action="store_true", default=None,
                   help="the memory (the digest teacher's and the pupil's) finds a plate dark by its tag unseen there "
                        "only lying on it (planner2d evolve's; experiment 250)")
    p.add_argument("--map-forget", type=float, metavar="SECONDS",
                   help="the map (the digest teacher's and the pupil's) fades toward unknown with this time constant "
                        "(planner2d evolve's; experiment 251)")
    p.add_argument("--teach-hold-rise", type=int, metavar="DECISIONS",
                   help="the digest teacher holds its call to get up, made as a charge stops, for that many decisions "
                        "more while the robot lies, so a pupil that lay on a little past the stop is told to get up "
                        "(planner2d score's; experiment 131; default: none)")
    p.add_argument("--teach-stay", type=float, metavar="BATTERY",
                   help="the battery below which the digest teacher, lying on a plate, gets up for no plate held lit "
                        "4 m or farther (planner2d score's; experiment 143; default: never)")
    p.add_argument("--dark-fed", type=float, nargs=2, metavar=("BATTERY", "PLATES"),
                   help="below BATTERY, once its memory knows PLATES plates, the senses (the digest teacher's and the "
                        "pupil's, recorded for its scores) show the plates the memory holds dark (planner2d's; "
                        "default: never)")
    p.add_argument("--keep-relight", action="store_true", default=None,
                   help="a plate the memory finds dark again keeps the relight expected (the digest teacher's and "
                        "the pupil's, recorded for its scores; planner2d's)")
    p.add_argument("--dark-relight", type=float, metavar="WALK",
                   help="of the plates the memory holds dark, the senses show the one cheapest to eat from, WALK "
                        "seconds of lying a metre walked to it (the digest teacher's and the pupil's, recorded for its "
                        "scores; planner2d's; experiment 145; default: the nearest)")
    p.add_argument("--dark-afford", action="store_true", default=None,
                   help="with --dark-relight, the nearest of those plates whose cost the battery lasts lying, the "
                        "cheapest only if it lasts none (the digest teacher's and the pupil's, recorded for its "
                        "scores; planner2d's; experiment 145)")
    p.add_argument("--dark-reserve", type=float, metavar="BATTERY",
                   help="with --dark-fed, the senses show the plates held dark below the walk to the nearest of them "
                        "and the wait there plus this, and the digest teacher explores fed above it (the teacher's and "
                        "the pupil's, recorded for its scores; planner2d's; experiment 148; default: --dark-fed's)")
    p.add_argument("--lit-afford", type=float, metavar="BATTERY",
                   help="lying on a plate, the senses hide a plate held lit whose walk the battery does not last with "
                        "this to spare (the digest teacher's and the pupil's, recorded for its scores; planner2d's; "
                        "experiment 148; default: they never do)")
    p.add_argument("--lit-afford-price", type=float, metavar="SECONDS",
                   help="with --lit-afford, the seconds of lying a metre of that walk costs as the crow flies (the "
                        "digest teacher's and the pupil's, recorded for its scores; planner2d's; experiment 172; "
                        "default: fast_reflex.WALK)")
    p.add_argument("--walk-gain", type=float, metavar="GAIN",
                   help="each robot prices its walks at its own pace, by the square of this over its forward gain "
                        "learnt (the digest teacher's and the pupil's, recorded for its scores; planner2d's; "
                        "experiment 186; default: at fast_reflex.WALK and PACE)")
    p.add_argument("--dark-idle", action="store_true", default=None,
                   help="with the frontier senses, once no frontier is left the senses show the plates held dark at "
                        "any battery (the digest teacher's and the pupil's, recorded for its scores; planner2d's; "
                        "experiment 149)")
    p.add_argument("--dark-hold", type=float, metavar="SECONDS",
                   help="the memory holds a plate dark this long at its first miss (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d's; experiment 152; default: the brain's own)")
    p.add_argument("--dark-lasts", type=float, metavar="BATTERY",
                   help="while a frontier is left, the senses hide a plate held dark whose walk and wait the battery "
                        "does not last with this to spare, and the digest teacher explores once they show none (the "
                        "teacher's and the pupil's, recorded for its scores; planner2d's; experiment 152)")
    p.add_argument("--explore-patience", type=float, nargs=2, metavar=("METRES", "PLATES"),
                   help="once the memory knows PLATES plates, after more than METRES walked for the frontier since it "
                        "last learnt a plate, the frontier senses go quiet until it learns another (the digest "
                        "teacher's and the pupil's, recorded for its scores; planner2d's; experiment 153)")
    p.add_argument("--dark-early", type=float, metavar="SECONDS",
                   help="the battery lasting the walk to and the wait at none of the plates held dark, the senses show "
                        "the nearest held dark this long or longer, which may have relit (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d's; experiment 164)")
    p.add_argument("--dark-last", type=float, metavar="BATTERY",
                   help="lying on a plate held dark whose relight the memory expects after the battery runs out, once "
                        "the battery lasts the walk to the plate held dark expected to relight soonest with less than "
                        "this to spare, the senses show that plate: a last walk (the digest teacher's and the pupil's, "
                        "recorded for its scores; planner2d's; experiment 199)")
    p.add_argument("--dark-last-relight", type=float, metavar="SECONDS",
                   help="with --dark-last, the last walk takes each plate held dark to relight this long after the "
                        "memory found it dark (the digest teacher's and the pupil's, recorded for its scores; "
                        "planner2d's; experiment 203; default: the memory's wait)")
    p.add_argument("--dark-reserve-any", type=float, metavar="BATTERY",
                   help="holding no plate lit, the senses show the plates held dark also below the walk to the nearest "
                        "of them and the wait there plus this, at any count of plates known (the digest teacher's and "
                        "the pupil's, recorded for its scores; planner2d's; experiment 203)")
    p.add_argument("--lit-explore", type=float, metavar="BATTERY",
                   help="while a frontier is left that the battery reaches with this battery to spare, the senses do "
                        "not show the plates held lit, so that fed the teacher explores (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d's; experiment 167)")
    p.add_argument("--frontier-turn", type=float, help="metres a radian off the heading adds to a frontier block "
                                                       "(planner2d evolve's)")
    p.add_argument("--frontier-reach", action="store_true", default=None,
                   help="the frontier is the unlooked cell cheapest to walk to (the digest teacher's and the pupil's, "
                        "recorded for its scores; planner2d evolve's)")
    p.add_argument("--frontier-free", action="store_true", default=None,
                   help="walked to over the floor the map holds free (the digest teacher's and the pupil's, recorded "
                        "for its scores; planner2d evolve's)")
    p.add_argument("--frontier-fallback", action="store_true", default=None,
                   help="with --frontier-free, once none is reached so, the frontier reached over the cells the map "
                        "does not hold free too (the digest teacher's and the pupil's, recorded for its scores; "
                        "planner2d evolve's; experiment 166)")
    p.add_argument("--frontier-border", action="store_true", default=None,
                   help="a block's cells not looked at beside an open block are frontier too (the digest teacher's "
                        "and the pupil's, recorded for its scores; planner2d evolve's; issue 58)")
    p.add_argument("--frontier-renew", type=float, nargs=2, metavar=("SECONDS", "BATTERY"), default=None,
                   help="with no frontier left while fewer plates are known than the flat has, the floor looked at is "
                        "forgotten with BATTERY or more, at most once every SECONDS (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d evolve's; experiment 171)")
    p.add_argument("--frontier-reopen", action="store_true", default=None,
                   help="with --frontier-renew, only the blocks' counts are forgotten, not the floor looked at (the "
                        "digest teacher's and the pupil's, recorded for its scores; planner2d evolve's; experiment "
                        "171)")
    p.add_argument("--frontier-renew-way", type=float, default=None, metavar="BATTERY",
                   help="with --frontier-renew, the renewed frontier goes quiet unless the battery spares the walk to "
                        "it and on to the plate held lit nearest it with this to spare (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d evolve's; experiment 175)")
    p.add_argument("--frontier-face", action="store_true", default=None,
                   help="a viewpoint of a wall not yet faced is frontier too (the digest teacher's and the pupil's, "
                        "recorded for its scores; planner2d evolve's; issue 53)")
    p.add_argument("--face-price", type=float, default=None,
                   help="with --frontier-face, a viewpoint's price in metres over its way (the digest teacher's and "
                        "the pupil's, recorded for its scores; planner2d evolve's; inf: only once no floor frontier "
                        "is left)")
    p.add_argument("--face-until", type=int, default=None, metavar="PLATES",
                   help="with --frontier-face, the viewpoints are frontier only while fewer than this many plates are "
                        "known (the digest teacher's and the pupil's, recorded for its scores; planner2d evolve's; "
                        "experiment 178)")
    p.add_argument("--face-way", type=float, default=None, metavar="BATTERY",
                   help="with --frontier-face, a viewpoint is frontier only while the battery spares this over the "
                        "walk to it and on to the nearest plate known (the digest teacher's and the pupil's, recorded "
                        "for its scores; planner2d evolve's; experiment 180)")
    p.add_argument("--glance", type=int, default=None, metavar="PLATES",
                   help="with --frontier-reach, while fewer than this many plates are known, it turns to face the "
                        "walls it passed (the digest teacher's and the pupil's, recorded for its scores; planner2d "
                        "evolve's; experiment 190)")
    p.add_argument("--glance-every", type=float, default=None, metavar="METRES",
                   help="with --glance, the metres walked between sweeps of glances (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d evolve's; experiment 190)")
    p.add_argument("--occlude", action="store_true", default=None,
                   help="the camera's look stops at what the map holds as an obstacle (the digest teacher's and the "
                        "pupil's, recorded for its scores; planner2d evolve's)")
    p.add_argument("--occlude-depth", type=float,
                   help="with --occlude: the look goes on this many metres past the first obstacle (the digest "
                        "teacher's and the pupil's, recorded for its scores; planner2d evolve's)")
    p.add_argument("--occlude-known", action="store_true", default=None,
                   help="with --occlude-depth: past the first obstacle the look goes on only over cells the map knows "
                        "(the digest teacher's and the pupil's, recorded for its scores; planner2d evolve's)")
    p.add_argument("--occlude-wall", type=float,
                   help="with --occlude-known: past the first obstacle the look first goes on over any cells for this "
                        "many metres (the digest teacher's and the pupil's, recorded for its scores; planner2d "
                        "evolve's)")
    p.add_argument("--camera-margin", type=float,
                   help="the map takes the floor free along a camera ray only up to a cell short of its reading over "
                        "1 + this (the digest teacher's and the pupil's, recorded for its scores; planner2d evolve's)")
    p.add_argument("--look-near", action="store_true", default=None,
                   help="with the camera's near limit: a ray at that limit looks no farther (the digest teacher's and "
                        "the pupil's, recorded for its scores; planner2d evolve's; experiment 181)")
    p.add_argument("--look-reach", type=float, metavar="METRES",
                   help="its look, the walls it faces and its glances go no farther than this (the digest teacher's "
                        "and the pupil's, recorded for its scores; planner2d evolve's; experiment 194)")
    p.add_argument("--pan", type=float, default=None, metavar="DEGREES",
                   help="awake and away from the plates it knows, the camera turns this far to the left and to the "
                        "right in turn, looking ahead between (the digest teacher's and the pupil's, recorded for its "
                        "scores; planner2d evolve's; experiment 193)")
    p.add_argument("--camera-walls", action="store_true", default=None,
                   help="the camera also gives how far the walls are across its field, put in the map (the digest "
                        "teacher's and the pupil's, recorded for its scores; planner2d evolve's)")
    p.add_argument("--camera-near", action="store_true", default=None,
                   help="the camera's walls cannot be nearer than forage2d.WALL_NEAR (recorded for its scores; "
                        "planner2d evolve's)")
    p.add_argument("--camera-measured", action="store_true", default=None,
                   help="the camera's walls are off as the real camera's measured errors (forage2d.MEASURED_BIAS; "
                        "recorded for its scores; planner2d evolve's)")
    p.add_argument("--alone", dest="changing", action="store_const", const="alone", default=False)
    p.add_argument("--roam", dest="changing", action="store_const", const="roam",
                   help="one tag at a time, moving to another wall every few minutes")
    p.add_argument("--mixed", dest="changing", action="store_const", const="mixed",
                   help="half the episodes --roam, half --alone")
    p.add_argument("--gap", type=float)
    p.add_argument("--life", type=float, default=600.0)
    p.add_argument("--seconds", type=float, default=forage2d.HEAT_SECONDS)
    p.add_argument("--foods", type=int, default=4)
    p.add_argument("--charger-area", type=float,
                   help="in a flat: a charger per this many m² of its rooms, at least --foods "
                        "(recorded for its scores; planner2d evolve's)")
    p.add_argument("--touch-awake", action="store_true", default=None,
                   help="only the touching while up and awake costs (recorded for its scores; planner2d evolve's)")
    p.add_argument("--regrow", type=float, default=30.0)
    p.add_argument("--margin", type=float, default=0.06)
    p.add_argument("--robust", type=float, default=0.5)
    p.add_argument("--pad", type=float, help="the food a charging dock: its plate's radius (m), as planner2d evolve's")
    p.add_argument("--rest", type=float, default=1.0, help="with --pad, it charges only moving less than this")
    p.add_argument("--charge", type=float, default=forage2d.EAT, help="with --pad, seconds to fill from empty")
    p.add_argument("--dock-out", type=float, help="with --pad, the plate's centre this far (m) out from its tag")
    p.add_argument("--plate-clear", type=float, default=0.0,
                   help="with --pad, no barrier post nearer than this (m) to a plate's centre")
    p.add_argument("--near-plate", action="store_true",
                   help="the pupil also senses its plate at the centimetres docking needs (planner2d.NEAR_INPUTS)")
    p.add_argument("--sleep", action="store_true",
                   help="with --pad and an oracle or digest teacher: charging only asleep (planner2d evolve's "
                        "--sleep); the pupil also senses asleep and charging and learns the teacher's fourth output, "
                        "the sleep")
    p.add_argument("--plates-known", action="store_true",
                   help="with --sleep: the pupil also senses how many plates its memory knows (planner2d.KNOWN_INPUTS; "
                        "the explorer teacher's --teach-explore-until reads it)")
    p.add_argument("--sense-charged", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2),
                   help="with --sleep: the pupil also senses whether its plate has charged it since it lay down "
                        "(planner2d.CHARGED_INPUTS; the waiting teacher's --teach-wait reads it; experiment 126); 2: "
                        "and whether it was charging at the last decision, which tells a charge that has just stopped "
                        "(the teacher's own state; experiment 209)")
    p.add_argument("--delay", type=float, help="with --sleep: charging starts that long after lying down (s)")
    p.add_argument("--heat", choices=("guess", "measured"), default="guess",
                   help="the servos' heat (the pupils before experiment 65: guess)")
    p.add_argument("--plate-weight", type=float, default=1.0,
                   help="how many times a decision within 1 m of the remembered plate weighs in the fit")
    p.add_argument("--dock-weight", type=float, default=1.0,
                   help="how many times as much again an awake decision within fast_reflex.NEAR_DOCK of the plate the "
                        "memory holds lit (the teacher's docking) weighs in the fit (experiment 161)")
    p.add_argument("--wall-weight", type=float, default=1.0,
                   help="how many times as much again an awake decision at a wall (an echo within WALL_NEAR, or the "
                        "map's danger at a side at least WALL_DANGER) weighs in the fit (experiment 234)")
    p.add_argument("--skip-lying-motion", action="store_true",
                   help="with --sleep: leave the motion commands untaught where the robot is awake and its teacher "
                        "lies down (the robot does not move then; experiment 159)")
    p.add_argument("--skip-asleep-motion", action="store_true",
                   help="with --sleep: leave the motion commands untaught where the robot senses itself asleep but for "
                        "the last decision of getting up (the robot does not move then; experiment 162)")
    p.add_argument("--skip-rising-sleep", action="store_true",
                   help="with --sleep: leave the sleep untaught at the decisions of getting up, where the robot senses "
                        "itself asleep but its wish to lie is not obeyed (experiment 191)")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--episodes", type=int, default=64, help="episodes every round")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--torch-threads", type=int,
                   help="torch's threads, for the training and the fit (default --threads: on a busy PC with Linux "
                        "each spins a core through the small steps and slows them down; issue 61)")
    p.add_argument("--fused-rnn", action="store_true",
                   help="train each window with torch's own tanh RNN in one call instead of decision by decision: the "
                        "same loss but for float rounding, about twice as fast; its pupils die as the loop's do "
                        "(exp208, issue 61)")
    p.add_argument("--processes", type=int, default=1,
                   help="processes to run a round's episodes in (each with --threads numba threads)")
    p.add_argument("--holdout", type=int, default=0,
                   help="also this many other episodes, the rules driving, to measure the fit on (not trained on)")
    p.add_argument("--champion", choices=["test", "last"], default="test",
                   help="the round kept as champion.npz: the best test, or the last round (in the mats' world the "
                        "16-episode test does not rise with the rounds and picks under-trained ones, exp232)")
    p.add_argument("--like", help="a planner2d evolve run whose world, senses and hidden units to take (its args.json)")
    p.add_argument("--run", required=True)
    like = argparse.ArgumentParser(add_help=False)
    like.add_argument("--like")
    saved = like.parse_known_args()[0].like
    if saved:
        saved = json.loads((Path(saved) / "args.json").read_text())
        p.set_defaults(**{k: v for k, v in saved.items() if k not in LOCAL})
    args = p.parse_args()
    out = Path(args.run)
    provenance.record(out)
    args.agent, args.frontier, args.path = "reflex", True, True
    args.forgetting = bool(getattr(args, "forgetting", False))
    # The digest teacher's explore also sets the senses the pupil learns with (dark plates shown when hungry): the
    # pupil is tested, scored and evolved with them too (planner2d's --dark-below; experiment 116).
    args.dark_below = args.teach_explore if args.teacher == "digest" else None
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    torch.set_num_threads(args.torch_threads or args.threads)
    import numba
    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = planner2d.Model(args.model)
    rules = (np.zeros(planner2d.RULES) if args.teacher == "hand"
             else np.zeros(0) if args.teacher in ("oracle", "oracle-seen", "digest")
             else np.load(args.teacher)["params"])
    if args.sleep and args.teacher not in ("oracle", "oracle-seen", "digest"):
        p.error("--sleep needs an oracle or digest teacher")
    if args.teacher == "digest" and not (args.near_plate and args.sleep):
        p.error("the digest teacher reads the plate near and the sleep: --near-plate and --sleep")
    args.plates_known = bool(getattr(args, "plates_known", False))
    if args.plates_known and not args.sleep:
        p.error("--plates-known comes after the sleep senses: needs --sleep")
    if args.sense_charged and not args.sleep:
        p.error("--sense-charged comes after the sleep senses: needs --sleep")
    if args.skip_lying_motion and not args.sleep:
        p.error("--skip-lying-motion reads the teacher's lying down: needs --sleep")
    if args.skip_asleep_motion and not args.sleep:
        p.error("--skip-asleep-motion reads whether the robot is asleep: needs --sleep")
    if args.skip_rising_sleep and not args.sleep:
        p.error("--skip-rising-sleep reads whether the robot is asleep: needs --sleep")
    if args.dock_weight != 1.0 and not args.sleep:
        p.error("--dock-weight reads whether the robot is awake: needs --sleep")
    if args.wall_weight != 1.0 and not args.sleep:
        p.error("--wall-weight reads whether the robot is awake: needs --sleep")
    size = planner2d.reflex_size(frontier=True, path=True, forgetting=args.forgetting, hidden=args.hidden,
                                 near=args.near_plate, sleep=args.sleep, known=args.plates_known,
                                 charged=args.sense_charged)
    inputs = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS +
              planner2d.NEAR_INPUTS * args.near_plate + planner2d.SLEEP_INPUTS * args.sleep +
              planner2d.KNOWN_INPUTS * args.plates_known + planner2d.CHARGED_INPUTS * args.sense_charged)
    init = planner2d.settings(args.init, argparse.Namespace()) if args.init else None
    params = (planner2d.grow(np.load(args.init)["params"], True, True, hidden=args.hidden, has_hidden=init.hidden,
                             near=args.near_plate, sleep=args.sleep, known=args.plates_known,
                             forgetting=args.forgetting, charged=args.sense_charged,
                             has_charged=int(init.sense_charged or 0))
              if args.init
              else rng.normal(0, 0.1, size))
    data, best = [], -float("inf")
    (out / "rounds.csv").write_text("round,share,loss_epochs,test,seconds,episodes_s,training_s,test_s\n")
    for k in range(args.rounds):
        start = time.time()
        share = 0.5 ** k
        seeds = rng.integers(0, TRAIN_END, args.episodes).tolist()
        data.append(shared(model, params, rules, seeds, share, args, rng))
        collected = time.time()
        params = train(params, data, inputs, args)
        trained = time.time()
        test = float(planner2d.run(model, params, TEST_SEEDS, args, robust=args.robust).mean())
        if test > best or args.champion == "last":
            np.savez(out / "champion.npz", params=params, generation=k, test=test)
        best = max(best, test)
        np.savez(out / f"round{k}.npz", params=params, generation=k, test=test)
        split = (collected - start, trained - collected, time.time() - trained)
        with open(out / "rounds.csv", "a") as f:
            f.write(f"{k},{share:.4f},{args.epochs},{test:.4f},{time.time() - start:.1f},"
                    + ",".join(f"{s:.1f}" for s in split) + "\n")
        print(f"round {k}: rules' share {share:.3f}, test {test:.3f} ({time.time() - start:.0f} s: episodes "
              f"{split[0]:.0f}, training {split[1]:.0f}, test {split[2]:.0f})", flush=True)
        if args.holdout:
            held = time.time()
            other = [shared(model, params, rules, rng.integers(0, TRAIN_END, args.holdout).tolist(), 1.0, args, rng)]
            fits = {"trained": fit(params, data, inputs, args), "held_out": fit(params, other, inputs, args)}
            (out / f"fit{k}.json").write_text(json.dumps(fits, indent=2))
            print("  fit (error, share within 0.1): " + ", ".join(f"{k} {e:.4f} {c:.3f}" for k, (e, c) in fits.items())
                  + f" ({time.time() - held:.0f} s)", flush=True)
    print(f"Best test {best:.4f}, champion ({args.champion}) in {out}/champion.npz")


if __name__ == "__main__":
    main()
