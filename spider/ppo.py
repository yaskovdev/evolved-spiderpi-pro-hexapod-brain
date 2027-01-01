"""
Recurrent PPO (Schulman et al. 2017, arXiv:1707.06347) for the reflex: a contest with evolution's CMA-ES on the same
brain, world and score (issue 41).

The policy is the reflex itself (planner2d's reflex with its map's senses: the same inputs, hidden units and outputs):
h = tanh(w_in [x, h]), its outputs w_out [1, h] the mean of a Gaussian before the tanh that makes them commands (the
walking commands, and the sleep asked for above 0), with a learned spread. Its mean exported is a reflex brain
(champion.npz) that planner2d score runs as it runs evolution's. The forgetting params, which no gradient reaches,
stay as they start (the --init brain's, else zero). A critic of its own (a GRU over the reflex's inputs, its hidden state and the
time) values each decision; it is not part of the brain.

The episodes are forage2d.run's, evolution's own (through planner2d.run, with evolution's settings), many arenas at
once, the compiled reflex (spider/fast_reflex.py) deciding with the noise added. A decision's reward is how much the
fitness evolution gets (minutes awake less the touching and the blows; forage2d.run's score) grew until the next one,
so an episode's rewards sum to its fitness. Every iteration: whole episodes in --arenas arenas, then GAE, and PPO's
clipped objective over --epochs passes of minibatches of --chunk decisions (truncated back-propagation through time,
each chunk starting from the hidden state the reflex had there), with Adam.

  SPIDER_FLAT=worlds/train python -m spider.ppo train --like runs/RUN --run runs/NAME
  SPIDER_FLAT=worlds/train python -m spider.ppo train --init runs/RUN/champion.npz --run runs/NAME

The world (and the reflex's senses and hidden units) are those --like's run (planner2d evolve's, its args.json) was
evolved in; with --init and no --like, the init's run. fitness.csv gets each iteration's mean return (with the noise),
the test (the mean policy on evolution's TEST_SEEDS, as evolve's test) every --test-every iterations, the wall time
and the decisions so far; champion.npz is the best by test. A run stopped resumes from its ppo.pt.

  python -m spider.ppo check --init BRAIN --seconds 120

checks that the export is exact (the reflex's fitness the same through the torch policy's weights) and that the
rewards sum to the fitness.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from spider.seeds import TRAIN_END
from spider import planner2d, provenance
from spider.fast_reflex import FastReflex
from spider.world2d import DECIDE, TEST_SEEDS

# What --like does not take from the run: its bookkeeping and evolution's settings.
LOCAL = {"command", "run", "init", "seed", "threads", "episodes", "generations", "population", "sigma", "device",
         "like", "flat", "extent"}
# Evolution's settings that change the world while it runs: this learner has none of them.
RAMPS = ("ramp", "standoff_ramp", "dock_ramp", "pad_ramp", "collision_ramp", "dock_out_ramp", "budget")


def sizes(args):
    """The reflex's inputs, hidden units and outputs in args' world."""
    inputs = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS * args.frontier + planner2d.PATH_INPUTS * args.path
              + planner2d.NEAR_INPUTS * bool(args.near_plate) + planner2d.SLEEP_INPUTS * bool(args.sleep))
    return inputs, args.hidden, 3 + bool(args.sleep)


class Policy(nn.Module):
    """The reflex in torch: rnn's weights are w_in's columns (inputs, then the hidden units; the first input is a
    constant 1, so no bias), head's are w_out's (its bias w_out's first column); log_std the noise's spread."""

    def __init__(self, inputs, hidden, outputs, std=0.5):
        super().__init__()
        self.rnn = nn.RNN(inputs, hidden, nonlinearity="tanh", bias=False, batch_first=True)
        self.head = nn.Linear(hidden, outputs)
        self.log_std = nn.Parameter(torch.full((outputs,), math.log(std)))
        self.forget = np.zeros(0)
        # In float64, as the compiled reflex: the brain exported is exactly the one trained.
        self.double()

    def forward(self, x, h):
        """x: batch x time x inputs, h: batch x hidden (before the first); the means (before the tanh) and the last h."""
        states, last = self.rnn(x.double(), h.double()[None])
        return self.head(states), last[0]

    def load(self, params):
        """Takes a reflex's params (planner2d's layout, see fast_reflex.FastReflex)."""
        hidden, inputs, outputs = self.rnn.hidden_size, self.rnn.input_size, self.head.out_features
        k = hidden * (inputs + hidden)
        w_in = torch.tensor(params[:k].reshape(hidden, inputs + hidden), dtype=torch.float64)
        w_out = torch.tensor(params[k:k + outputs * (hidden + 1)].reshape(outputs, hidden + 1), dtype=torch.float64)
        with torch.no_grad():
            self.rnn.weight_ih_l0.copy_(w_in[:, :inputs])
            self.rnn.weight_hh_l0.copy_(w_in[:, inputs:])
            self.head.bias.copy_(w_out[:, 0])
            self.head.weight.copy_(w_out[:, 1:])
        self.forget = np.asarray(params[k + outputs * (hidden + 1):], float)
        return self

    def params(self):
        """The reflex's params of the mean policy."""
        with torch.no_grad():
            w_in = torch.cat([self.rnn.weight_ih_l0, self.rnn.weight_hh_l0], 1)
            w_out = torch.cat([self.head.bias[:, None], self.head.weight], 1)
        return np.concatenate([w_in.numpy().ravel(), w_out.numpy().ravel(), self.forget])


class Critic(nn.Module):
    """Values a decision from the reflex's inputs, its hidden state before it and the share of the episode gone."""

    def __init__(self, inputs, hidden, units=64):
        super().__init__()
        self.gru = nn.GRU(inputs + hidden + 1, units, batch_first=True)
        self.head = nn.Linear(units, 1)

    def forward(self, x, state):
        out, last = self.gru(x, state[None])
        return self.head(out)[..., 0], last[0]


class Sampler:
    """An agent for forage2d.run: the compiled reflex with the policy's noise added to its outputs, keeping every
    decision's inputs, hidden state before it, noise (in units of the spread), the running fitness and which of its
    outputs counted: the walking commands only awake, not overheated and not asking to sleep, any only alive."""

    def __init__(self, model, params, seeds, args, std, rng):
        n = len(seeds)
        self.reflex = FastReflex(model, np.repeat(np.asarray(params, float)[None], n, 0), 1, args.life,
                                 hidden=args.hidden, occlude=bool(getattr(args, "occlude", False)),
                                 cone=bool(getattr(args, "sonar_cone", False)),
                                 charged=int(getattr(args, "sense_charged", False) or 0))
        self.copies, self.life, self.std, self.rng = 1, args.life, np.asarray(std, float), rng
        self.seconds = args.seconds
        self.keys = ("x", "h", "eps", "alive", "walk", "score", "time")
        self.rec = {k: [] for k in self.keys}

    def __call__(self, o):
        r = self.reflex
        h = r.h.copy()
        eps = self.rng.standard_normal(r.noise.shape) if self.std.any() else np.zeros(r.noise.shape)
        r.noise[:] = eps * self.std
        command = r(o)
        alive = np.asarray(o["alive"], bool)
        walk = alive & ~np.asarray(o["overheated"], bool) & (np.asarray(o["asleep"]) <= 0)
        if command.shape[1] > 3:
            walk &= command[:, 3] <= 0
        for key, value in zip(self.keys, (r.sensed.copy(), h, eps, alive, walk,
                                          np.asarray(o["score"], float).copy(),
                                          np.full(len(h), o["time"] / self.seconds, np.float32))):
            self.rec[key].append(value)
        return command

    def data(self, fitness):
        """arenas x decisions arrays, with the rewards: the fitness's growth to the next decision (to the end for the
        last)."""
        d = {k: np.stack(v, 1) for k, v in self.rec.items()}
        score = np.concatenate([d["score"], np.ravel(fitness)[:, None]], 1)
        d["reward"] = np.diff(score, axis=1)
        return d


def episodes(model, params, seeds, args, std, rng):
    sampler = Sampler(model, params, seeds, args, std, rng)
    fitness = planner2d.run(model, None, seeds, args, robust=args.robust, hints=True, agent=sampler)
    return np.ravel(fitness), sampler.data(fitness)


def chunks(a, length):
    """arenas x decisions x ... to (arenas x chunks) x length x ..., padded with zeros to whole chunks."""
    n, k = a.shape[:2]
    c = -(-k // length)
    a = np.concatenate([a, np.zeros((n, c * length - k, *a.shape[2:]), a.dtype)], 1)
    return a.reshape(n * c, length, *a.shape[2:])


def advantages(reward, value, alive, gamma, lam):
    """GAE over arenas x decisions; a robot dead is worth nothing, and so is the end of the episode."""
    value = value * alive
    nxt = np.concatenate([value[:, 1:], np.zeros((len(value), 1))], 1)
    going = np.concatenate([alive[:, 1:], np.zeros((len(value), 1), bool)], 1)
    delta = reward + gamma * nxt - value
    adv, last = np.zeros_like(delta), np.zeros(len(delta))
    for t in range(delta.shape[1] - 1, -1, -1):
        last = delta[:, t] + gamma * lam * going[:, t] * last
        adv[:, t] = last
    return adv * alive


def update(policy, critic, optimiser, d, args, train_policy):
    """PPO's epochs on one iteration's episodes; returns (approximate KL, value loss, policy epochs run)."""
    n, k = d["alive"].shape
    T = args.chunk
    x = torch.tensor(chunks(d["x"], T))
    h0 = torch.tensor(d["h"][:, ::T].reshape(-1, d["h"].shape[2]))
    eps = torch.tensor(chunks(d["eps"], T))
    alive = torch.tensor(chunks(d["alive"], T))
    outputs = eps.shape[2]
    mask = alive[..., None].repeat(1, 1, outputs)
    mask[..., :3] &= torch.tensor(chunks(d["walk"], T))[..., None]
    critic_in = torch.cat([x, torch.tensor(chunks(d["h"], T)), torch.tensor(chunks(d["time"], T))[..., None]],
                          2).float()
    with torch.no_grad():
        mean_old, _ = policy(x, h0)
        std_old = policy.log_std.exp()
        u = mean_old + std_old * eps
        logp_old = ((-0.5 * eps ** 2 - policy.log_std) * mask).sum(2)
        # The critic's state at each chunk's start, from a pass over the whole episodes.
        c = -(-k // T)
        per = critic_in.reshape(n, c, T, -1)
        state, values, starts = torch.zeros(n, critic.gru.hidden_size), [], []
        for j in range(c):
            starts.append(state)
            v, state = critic(per[:, j], state)
            values.append(v)
        c0 = torch.stack(starts, 1).reshape(n * c, -1)
        value = torch.stack(values, 1).reshape(n, c * T)[:, :k].double().numpy()
    adv = advantages(d["reward"], value, d["alive"], args.gamma, args.lam)
    ret = torch.tensor(chunks(adv + value * d["alive"], T), dtype=torch.float32)
    adv = torch.tensor(chunks(adv, T), dtype=torch.float32)
    acting = mask.any(2)
    a = adv[acting]
    adv = torch.where(acting, (adv - a.mean()) / (a.std() + 1e-8), torch.zeros(()))
    keep = torch.nonzero(alive.any(1))[:, 0]
    batch = max(1, -(-len(keep) // args.minibatches))
    kl, value_loss, epochs = 0.0, 0.0, 0
    for epoch in range(args.epochs):
        order = keep[torch.randperm(len(keep))]
        kls = []
        for b in range(0, len(order), batch):
            i = order[b:b + batch]
            v, _ = critic(critic_in[i], c0[i])
            m = alive[i].float()
            loss_v = (((v - ret[i]) ** 2) * m).sum() / m.sum().clamp(min=1)
            loss = args.value_coef * loss_v
            if train_policy:
                mean, _ = policy(x[i], h0[i])
                z = (u[i] - mean) / policy.log_std.exp()
                logp = ((-0.5 * z ** 2 - policy.log_std) * mask[i]).sum(2)
                log_ratio = logp - logp_old[i]
                ratio = log_ratio.exp()
                act = acting[i].float()
                surrogate = torch.min(ratio * adv[i], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[i])
                loss_p = -(surrogate * act).sum() / act.sum().clamp(min=1)
                entropy = (policy.log_std * mask[i]).sum(2)
                loss = loss + loss_p - args.entropy * (entropy * act).sum() / act.sum().clamp(min=1)
                with torch.no_grad():
                    kls.append((((ratio - 1) - log_ratio) * act).sum().item() / max(act.sum().item(), 1))
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], args.max_grad_norm)
            optimiser.step()
            with torch.no_grad():
                policy.log_std.clamp_(math.log(args.min_std), math.log(args.max_std))
            value_loss = loss_v.item()
        epochs += 1
        kl = float(np.mean(kls)) if kls else 0.0
        if train_policy and args.target_kl and kl > args.target_kl:
            break
    return kl, value_loss, epochs if train_policy else 0


def world(args, p):
    """args with the world of --like's run (or --init's), as distil's --like, the flags given overriding it."""
    like = args.like or (str(Path(args.init).parent) if args.init and (Path(args.init).parent / "args.json").exists()
                         else None)
    if like:
        saved = json.loads((Path(like) / "args.json").read_text())
        given = vars(p.parse_args())
        defaults = vars(p.parse_args([a for a in ("train", "--run", args.run)]))
        for key, value in saved.items():
            if key not in LOCAL and given.get(key) == defaults.get(key):
                setattr(args, key, value)
        args.like = like
        if saved.get("flat") != os.environ.get("SPIDER_FLAT"):
            print(f"note: {like} was evolved with SPIDER_FLAT={saved.get('flat')}, this runs with "
                  f"{os.environ.get('SPIDER_FLAT')}", flush=True)
    for key in RAMPS:
        if getattr(args, key, None):
            raise SystemExit(f"--{key.replace('_', '-')} (a world changing while it learns) is not supported")
    args.agent, args.frontier, args.path = "reflex", True, True
    for key in ("forgetting", "near_plate", "sleep"):
        setattr(args, key, bool(getattr(args, key, False)))
    args.hidden = args.hidden or planner2d.REFLEX_HIDDEN
    return args


def start(args):
    """The starting policy: --init's brain grown to args' reflex, else small random weights."""
    inputs, hidden, outputs = sizes(args)
    std = args.std if args.std is not None else 0.1 if args.init else 0.5
    policy = Policy(inputs, hidden, outputs, std)
    if args.init:
        params = planner2d.grow(np.load(args.init)["params"], True, True, args.forgetting, hidden,
                                planner2d.settings(args.init, argparse.Namespace()).hidden, near=args.near_plate,
                                sleep=args.sleep)
    else:
        rng = np.random.default_rng([args.seed, 5])
        params = np.concatenate([rng.normal(0, args.init_scale, hidden * (inputs + hidden)),
                                 rng.normal(0, 0.01, outputs * (hidden + 1)),
                                 np.zeros(planner2d.FORGET_PARAMETERS * args.forgetting)])
    assert len(params) == planner2d.reflex_size(True, True, args.forgetting, hidden, args.near_plate, args.sleep)
    return policy.load(params)


def train(args, p):
    out = Path(args.run)
    provenance.record(out)
    state_file = out / "ppo.pt"
    if state_file.exists():
        saved = json.loads((out / "args.json").read_text())
        for key, value in saved.items():
            if key not in ("threads", "iterations"):
                setattr(args, key, value)
        if (saved.get("flat"), saved.get("extent")) != (os.environ.get("SPIDER_FLAT"), planner2d.EXTENT):
            raise SystemExit(f"{out} was trained with SPIDER_FLAT={saved.get('flat')}: set it as then")
    else:
        args = world(args, p)
        args.command = "ppo"
        args.flat, args.extent = os.environ.get("SPIDER_FLAT"), planner2d.EXTENT
    planner2d.limit_threads(args.threads)
    torch.manual_seed(args.seed)
    model = planner2d.Model(args.model)
    policy = start(args)
    inputs, hidden, outputs = sizes(args)
    critic = Critic(inputs, hidden, args.critic_units)
    optimiser = torch.optim.Adam([{"params": policy.parameters(), "lr": args.lr},
                                  {"params": critic.parameters(), "lr": args.critic_lr}])
    if state_file.exists():
        state = torch.load(state_file, weights_only=False)
        policy.load_state_dict(state["policy"])
        policy.forget = state["forget"]
        critic.load_state_dict(state["critic"])
        optimiser.load_state_dict(state["optimiser"])
        iteration, best, decisions, wall = state["iteration"], state["best"], state["decisions"], state["wall"]
        print(f"Resuming {out} at iteration {iteration}", flush=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("iteration,return,test,std,kl,value_loss,epochs,seconds,wall,decisions\n")
        iteration, best, decisions, wall = 0, -float("inf"), 0, 0.0
    while iteration <= args.iterations:
        began = time.time()
        params = policy.params()
        test = ""
        if iteration % args.test_every == 0 or iteration == args.iterations:
            value = float(planner2d.run(model, params, TEST_SEEDS, args, robust=args.robust).mean())
            test = f"{value:.4f}"
            if value > best:
                best = value
                np.savez(out / "champion.npz", params=params, generation=iteration, test=value)
        if iteration == args.iterations:
            with open(out / "fitness.csv", "a") as f:
                f.write(f"{iteration},,{test},,,,,{time.time() - began:.2f},{wall + time.time() - began:.1f},"
                        f"{decisions}\n")
            print(f"iteration {iteration}: test {test}", flush=True)
            break
        rolling = time.time()
        seeds = np.random.default_rng(args.seed * 1_000_003 + iteration).integers(0, TRAIN_END, args.arenas).tolist()
        std = policy.log_std.detach().exp().double().numpy()
        fitness, d = episodes(model, params, seeds, args, std, np.random.default_rng([args.seed, iteration, 7]))
        error = float(np.abs(d["reward"].sum(1) - fitness).max())
        assert error < 1e-6, f"the rewards sum to the fitness only within {error}"
        decisions += d["alive"].size
        rolled = time.time() - rolling
        kl, value_loss, epochs = update(policy, critic, optimiser, d, args, iteration >= args.warmup)
        seconds = time.time() - began
        wall += seconds
        with open(out / "fitness.csv", "a") as f:
            f.write(f"{iteration},{fitness.mean():.4f},{test},{' '.join(f'{s:.4f}' for s in std)},{kl:.5f},"
                    f"{value_loss:.5f},{epochs},{seconds:.2f},{wall:.1f},{decisions}\n")
        print(f"iteration {iteration}: return {fitness.mean():.2f} {('test ' + test) if test else ''} kl {kl:.4f} "
              f"value loss {value_loss:.4f} ({rolled:.1f} s episodes, {time.time() - rolling - rolled:.1f} s update, "
              f"{d['alive'].size / rolled:.0f} decisions/s)", flush=True)
        iteration += 1
        torch.save({"policy": policy.state_dict(), "forget": policy.forget, "critic": critic.state_dict(),
                    "optimiser": optimiser.state_dict(), "iteration": iteration, "best": best,
                    "decisions": decisions, "wall": wall}, state_file.with_suffix(".tmp"))
        state_file.with_suffix(".tmp").replace(state_file)
    print(f"Best test {best:.4f}, champion in {out}/champion.npz")


def check(args):
    """The export exact and the rewards summing to the fitness: prints them as JSON."""
    planner2d.limit_threads(args.threads)
    world_args = planner2d.settings(args.init, argparse.Namespace(device="cpu"))
    world_args.seconds, world_args.robust = args.seconds, False
    params = np.load(args.init)["params"]
    frontier, path, _, hidden, near, sleep, known = planner2d.layout(len(params), world_args.hidden)
    if known:
        raise NotImplementedError("PPO's policy has no plates-known sense (planner2d.KNOWN_INPUTS)")
    world_args.hidden = hidden
    model = planner2d.Model(world_args.model)
    policy = Policy(*sizes(argparse.Namespace(frontier=frontier, path=path, hidden=hidden, near_plate=near,
                                              sleep=sleep))).load(params)
    exported = policy.params()
    seeds = args.seeds
    outputs = policy.head.out_features
    reflex = planner2d.run(model, params, seeds, world_args, robust=world_args.robust, hints=True).ravel()
    through, d = episodes(model, exported, seeds, world_args, np.zeros(outputs), np.random.default_rng(1))
    noisy, e = episodes(model, exported, seeds, world_args, np.full(outputs, 0.3), np.random.default_rng(1))
    # The torch policy's hidden states on the reflex's own inputs, against the reflex's.
    with torch.no_grad():
        states, _ = policy.rnn(torch.tensor(d["x"]).double(), torch.tensor(d["h"][:, 0]).double()[None])
    result = {"params_error": float(np.abs(exported - params).max()), "reflex": reflex.tolist(),
              "exported": through.tolist(), "reward_sum": d["reward"].sum(1).tolist(),
              "noisy": noisy.tolist(), "noisy_reward_sum": e["reward"].sum(1).tolist(),
              "hidden_error": float(np.abs(states[:, :-1].numpy() - d["h"][:, 1:]).max())}
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run", required=True)
    t.add_argument("--like", help="a planner2d evolve run whose world, senses and hidden units to take (its args.json; "
                                  "default --init's run)")
    t.add_argument("--init", help="start from this reflex brain (a champion.npz), else from small random weights")
    t.add_argument("--model", default="gaits/self-model1.npz")
    t.add_argument("--hidden", type=int, help="the reflex's hidden units (default --like's)")
    t.add_argument("--iterations", type=int, default=1000)
    t.add_argument("--arenas", type=int, default=64, help="episodes (arenas) every iteration, all at once")
    t.add_argument("--std", type=float,
                   help="the noise's spread at first, before the tanh (default 0.5, with --init 0.1)")
    t.add_argument("--min-std", type=float, default=0.01)
    t.add_argument("--max-std", type=float, default=1.0)
    t.add_argument("--init-scale", type=float, default=0.1, help="from scratch: the spread of w_in's random weights")
    t.add_argument("--lr", type=float, default=3e-4, help="the policy's (Adam's) learning rate")
    t.add_argument("--critic-lr", type=float, default=1e-3)
    t.add_argument("--critic-units", type=int, default=64)
    t.add_argument("--warmup", type=int, default=0,
                   help="iterations at first that train only the critic, the policy frozen (with --init: so that "
                        "the first updates of a good brain are not led by a critic that knows nothing)")
    t.add_argument("--gamma", type=float, default=0.998, help="the discount a decision (DECIDE s)")
    t.add_argument("--lam", type=float, default=0.95, help="GAE's lambda")
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--minibatches", type=int, default=8)
    t.add_argument("--chunk", type=int, default=32, help="decisions back-propagated through at once")
    t.add_argument("--entropy", type=float, default=0.0)
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--max-grad-norm", type=float, default=0.5)
    t.add_argument("--target-kl", type=float, default=0.02,
                   help="an iteration's epochs stop when the approximate KL passes this (0: never)")
    t.add_argument("--test-every", type=int, default=5)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--threads", type=int, default=4)
    c = sub.add_parser("check")
    c.add_argument("--init", required=True)
    c.add_argument("--seconds", type=float, default=120.0)
    c.add_argument("--seeds", type=int, nargs="+", default=[2000000, 2000001])
    c.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.command == "train":
        train(args, p)
    else:
        check(args)


if __name__ == "__main__":
    main()
