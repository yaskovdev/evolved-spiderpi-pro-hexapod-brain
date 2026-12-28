"""
DreamerV3 (Hafner et al. 2023, danijar/dreamerv3) in the flat world: the learned world model's step 1. Its action is
the option of spider/options.py, walk to p and stay there t, p given as an anchor the memory names (where it stands,
the frontier, or one of the plates it knows) and an offset from it, so that a plate's 0.15 m pad is one choice, not a
regression of metres; its inputs what Options.observe says (the memory's vector and its map's picture), its reward the
judge's (score's energy). No teacher, no hint: what it learns of the world is its own world model's.

The options end at different decisions for different robots, so this has its own driver (embodied.Driver steps every
env at once): worker processes each run a batch of training arenas, an episode after another, none waiting for
another, and the agent's policy runs on the robots of the workers that have asked, the carry, the replay and the
training seeing only those (and those whose episode ended there, as their last step). It trains till --budget
robot-seconds are simulated (the measure the design compares at: the pupil's distil is 8 rounds of 64 arenas of
21600 s, 1.1e7), and every --eval-every robot-seconds it scores on score's arenas and keeps the agent then
(LOGDIR/budget/<robot-seconds>).

    PYTHONPATH=.:<dreamerv3> python -m spider.dreamer_flat --logdir runs/exp269 [--workers 32 --robots 8 --budget 1.1e8]
        runs/exp93-memory/champion.npz <score's flags> [-- dreamerv3's flags: --batch_size 16 ...]
    ... --logdir runs/exp269 [--at 1.1e+07] --evaluate 1800,3600 runs/exp93-memory/champion.npz <score's flags>

It needs danijar/dreamerv3 importable (its requirements: jax 0.4.33, numpy below 2).
"""
import argparse
import math
import pathlib
import sys
import time

import numpy as np

from spider.option_search import evaluate, report
from spider.options import BODY_INPUTS, PICTURE, PLATE_INPUTS, PLATES, VECTOR, WINDOW, Options
from spider.steps import Steps, score_args

# The anchors: where it stands, the frontier, the plates of the observation's slots; the offset at most OFFSET m.
HERE, FRONTIER = 0, 1
ANCHORS = 2 + PLATES
OFFSET = 2.0
# The longest stay (s); the action's t is STAY_MAX times the square of its half above -1.
STAY_MAX = 600.0
# The training arenas: seeds from TRAIN_BASE on, none of score's (planner2d.EPISODE_BASE's).
TRAIN_BASE = 3_000_000


def spaces():
    import elements
    obs = {"vector": elements.Space(np.float32, (VECTOR,)), "image": elements.Space(np.uint8, (PICTURE, PICTURE, 3)),
           "reward": elements.Space(np.float32), "is_first": elements.Space(bool), "is_last": elements.Space(bool),
           "is_terminal": elements.Space(bool)}
    act = {"anchor": elements.Space(np.int32, (), 0, ANCHORS), "offset": elements.Space(np.float32, (2,), -1, 1),
           "stay": elements.Space(np.float32, (1,), -1, 1)}
    return obs, act


def option(vector, acts, options, robots):
    """The options (p, t) of the robots asking, from the agent's actions for them and what they observe."""
    m = options.map
    anchor = np.asarray(acts["anchor"], np.int64)
    offset = np.clip(np.asarray(acts["offset"], float), -1, 1) * OFFSET
    stay = STAY_MAX * ((np.clip(np.asarray(acts["stay"], float)[:, 0], -1, 1) + 1) / 2) ** 2
    p = m.pos[robots].copy()
    for q, r in enumerate(robots):
        a = anchor[q]
        if a == FRONTIER and vector[q, 10] > 0:
            p[q] = m.pos[r] + vector[q, 11:13] * WINDOW
        elif a >= 2 and vector[q, BODY_INPUTS + (a - 2) * PLATE_INPUTS] > 0:
            p[q] = m.food[r, a - 2, :2]
    return p + offset, stay


# The policy runs on the rows that ask, padded to a power of two (at least SMALLEST): few shapes for jax to compile.
SMALLEST = 16


def bucket(n):
    return max(SMALLEST, 1 << max(0, int(n - 1).bit_length()))


def blank(n):
    return {"vector": np.zeros((n, VECTOR), np.float32), "image": np.zeros((n, PICTURE, PICTURE, 3), np.uint8),
            "reward": np.zeros(n, np.float32), "is_first": np.zeros(n, bool), "is_last": np.zeros(n, bool),
            "is_terminal": np.zeros(n, bool)}


class Brains:
    """The agent's policy for n robots: each robot's carry (the agent's own, a list item a robot), the policy run on
    those asked only."""

    def __init__(self, agent, n, mode):
        self.agent, self.mode = agent, mode
        self.carry = agent.init_policy(n)
        self.pad = agent.init_policy(1)

    def __call__(self, rows, obs):
        import jax
        k, size = len(rows), bucket(len(rows))
        padded = blank(size)
        padded["is_first"][k:] = True
        for key, value in obs.items():
            padded[key][:k] = value
        listed = lambda x: isinstance(x, list)
        carry = jax.tree.map(lambda c, p: [c[i] for i in rows] + p * (size - k), self.carry, self.pad, is_leaf=listed)
        new, acts, outs = self.agent.policy(carry, padded, mode=self.mode)

        def put(c, n):
            for j, i in enumerate(rows):
                c[i] = n[j]
            return c
        self.carry = jax.tree.map(put, self.carry, new, is_leaf=listed)
        cut = lambda x: np.asarray(x)[:k]
        return {key: cut(v) for key, v in acts.items()}, {key: cut(v) for key, v in outs.items()}


class Policy:
    """The agent as a policy for option_search.evaluate: a Brains per episode (per Options)."""

    def __init__(self, agent, mode="eval"):
        self.agent, self.mode = agent, mode
        self.options = None

    def __call__(self, options, ask, vector, picture):
        if options is not self.options:
            self.options, self.brains = options, Brains(self.agent, options.n, self.mode)
            self.first = np.ones(options.n, bool)
        obs = {"vector": vector, "image": picture, "reward": options.reward[ask].astype(np.float32),
               "is_first": self.first[ask]}
        acts, _ = self.brains(ask, obs)
        self.first[ask] = False
        return option(vector, acts, options, ask)


def dreamer_config(argv, logdir):
    import elements
    import ruamel.yaml as yaml
    import dreamerv3
    folder = pathlib.Path(dreamerv3.__file__).parent
    configs = yaml.YAML(typ="safe").load((folder / "configs.yaml").read_text())
    parsed, other = elements.Flags(configs=["defaults", "size12m"]).parse_known(argv)
    config = elements.Config(configs["defaults"])
    for name in parsed.configs:
        config = config.update(configs[name])
    config = config.update({"logdir": str(logdir), "task": "spider_flat", "logger.outputs": ["jsonl"],
                            "run.log_every": 300, "run.save_every": 1800, "run.report_every": 600,
                            "replay.size": 1e6, "replay.chunksize": 64,
                            "jax.prealloc": False, "run.usage.nvsmi": False})
    return elements.Flags(config).parse(other)


def make_agent(config):
    import elements
    from dreamerv3.agent import Agent
    obs, act = spaces()
    return Agent(obs, act, elements.Config(
        **config.agent, logdir=config.logdir, seed=config.seed, jax=config.jax, batch_size=config.batch_size,
        batch_length=config.batch_length, replay_context=config.replay_context, report_length=config.report_length,
        replica=config.replica, replicas=config.replicas))


def worker(conn, flags, seconds):
    """A process of its own running a batch of training arenas, an episode after another, for train's agent: each
    reply the robots that ask (and those whose episode ended), with what they observe; the last of an episode its
    result too."""
    from spider import planner2d
    args = score_args(flags)
    args.seconds = seconds
    planner2d.limit_threads(1)
    model = planner2d.Model(args.model, args.device)
    options = recorded = None
    while True:
        message = conn.recv()
        if message[0] == "reset":
            _, seeds, robust = message
            options = Options(Steps(args, seeds, robust=robust, stats=True, model=model))
            ask, _ = options.reset()
            recorded = np.zeros(options.n, bool)
            vector, picture = options.observe(ask)
            conn.send({"ask": ask, "vector": vector, "picture": picture, "reward": options.reward[ask],
                       "ended": np.zeros(0, np.int64), "terminal": np.zeros(0, bool), "done": False,
                       "first": True})
        elif message[0] == "act":
            ask = message[1]["ask"]
            if ask.size:
                options.give(ask, *option(message[1]["vector"], message[1]["acts"], options, ask))
            ask, rewards, last, terminal = options.run()
            # Those whose episode ended here: their last step (no option follows; its action is not taken).
            ended = np.flatnonzero(last & ~recorded)
            assert not np.intersect1d(ended, ask).size
            recorded[ended] = True
            rows = np.concatenate([ask, ended])
            vector, picture = options.observe(rows) if rows.size else (None, None)
            reply = {"ask": ask, "vector": vector, "picture": picture, "reward": rewards[rows], "ended": ended,
                     "terminal": terminal[ended], "done": options.done, "first": False}
            if options.done:
                reply["fitness"], reply["deaths"] = options.steps.fitness, options.terminal.copy()
            conn.send(reply)
        else:
            return


def train(args, flags, config, workers, robots, seconds, budget, eval_every):
    """DreamerV3 on workers x robots training arenas, each worker's episodes its own (none waits for another), till
    budget robot-seconds are simulated; score's arenas every eval_every robot-seconds, the agent kept then."""
    import json
    import multiprocessing
    import elements
    import embodied
    from multiprocessing.connection import wait
    from dreamerv3.main import make_logger, make_replay, make_stream
    from spider import planner2d
    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")
    agent, replay, logger = make_agent(config), make_replay(config, "replay"), make_logger(config)
    step = logger.step
    batch_steps = config.batch_size * config.batch_length
    should_train = elements.when.Ratio(config.run.train_ratio / batch_steps)
    should_log = embodied.LocalClock(config.run.log_every)
    should_save = embodied.LocalClock(config.run.save_every)
    model = planner2d.Model(args.model, args.device)
    train_agg, epstats = elements.Agg(), elements.Agg()
    stream_train = iter(agent.stream(make_stream(config, replay, "train")))
    carry_train = [agent.init_train(config.batch_size)]
    # The replay is not kept: it is GBs, and a run resumed refills it.
    cp = elements.Checkpoint(logdir / "ckpt")
    cp.step, cp.agent = step, agent
    cp.load_or_save()
    kept = pathlib.Path(str(logdir)) / "budget.json"
    state = json.loads(kept.read_text()) if kept.exists() else {"simulated": 0.0, "episodes": 0, "evaluated": -1}
    context = multiprocessing.get_context("spawn")
    pipes = []
    for _ in range(workers):
        mine, theirs = context.Pipe()
        context.Process(target=worker, args=(theirs, flags, seconds), daemon=True).start()
        pipes.append(mine)
    brains = Brains(agent, workers * robots, "train")
    first = np.ones(workers * robots, bool)
    wall, calls = time.time(), 0
    spent = {"learn": 0.0, "policy": 0.0, "replay": 0.0, "wait": 0.0, "eval": 0.0}

    def start(w):
        e = state["episodes"]
        state["episodes"] += 1
        base = TRAIN_BASE + e * robots
        pipes[w].send(("reset", list(range(base, base + robots)), e % 2 == 1))
        first[w * robots:(w + 1) * robots] = True

    def learnt():
        began = time.time()
        if len(replay) >= batch_steps:
            for _ in range(should_train(step)):
                batch = next(stream_train)
                carry_train[0], outs, mets = agent.train(carry_train[0], batch)
                if "replay" in outs:
                    replay.update(outs["replay"])
                train_agg.add(mets, prefix="train")
        spent["learn"] += time.time() - began

    def evaluated():
        began = time.time()
        scores = {"robot_seconds": state["simulated"]}
        for world in ("nominal", "robust"):
            fit, st, lived = evaluate(Policy(agent), args, robust=world == "robust", model=model)
            report(f"{world} @{state['simulated']:.3g} robot-s", fit, st, lived, args.seconds)
            scores[f"eval/{world}"] = float(fit.mean())
            scores[f"eval/{world}_error"] = float(fit.std() / np.sqrt(fit.size))
            scores[f"eval/{world}_deaths"] = float(np.mean(lived < args.seconds - 1))
        logger.add(scores)
        logger.write()
        snapshot = elements.Checkpoint(logdir / "budget" / f"{state['simulated']:.4g}")
        snapshot.agent = agent
        snapshot.save()
        state["evaluated"] = state["simulated"]
        spent["eval"] += time.time() - began

    for w in range(workers):
        start(w)
    while state["simulated"] < budget:
        if state["evaluated"] < 0 or state["simulated"] - state["evaluated"] >= eval_every:
            evaluated()
        began = time.time()
        ready = wait(pipes)
        replies = {pipes.index(pipe): pipe.recv() for pipe in ready}
        spent["wait"] += time.time() - began
        rows, parts = [], []
        for w, got in replies.items():
            mine = w * robots + np.concatenate([got["ask"], got["ended"]])
            if not mine.size:
                continue
            k = len(got["ask"])
            part = blank(mine.size)
            part["vector"], part["image"] = got["vector"], got["picture"]
            part["reward"] = got["reward"].astype(np.float32)
            part["is_first"][:k] = first[mine[:k]]
            part["is_last"][k:] = True
            part["is_terminal"][k:] = got["terminal"]
            rows.append(mine)
            parts.append(part)
        asked = bool(rows)
        if asked:
            rows = np.concatenate(rows)
            obs = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            began = time.time()
            acts, outs = brains(rows, obs)
            spent["policy"] += time.time() - began
            first[rows] = False
            calls += 1
        # Each worker its asking robots' actions (or its next episode): they walk while the agent learns.
        at = 0
        for w, got in replies.items():
            k, size = len(got["ask"]), len(got["ask"]) + len(got["ended"])
            if got["done"]:
                fitness, deaths = got["fitness"], got["deaths"]
                state["simulated"] += robots * seconds
                epstats.add({"fitness": float(fitness.mean()), "deaths": float(deaths.mean())})
                logger.add({"score": float(fitness.mean())}, prefix="episode")
                start(w)
            else:
                pick = slice(at, at + k)
                pipes[w].send(("act", {"ask": got["ask"], "vector": obs["vector"][pick],
                                       "acts": {key: v[pick] for key, v in acts.items()}}))
            at += size
        if asked:
            began = time.time()
            last = obs["is_last"]
            acts = {key: np.where(last.reshape(-1, *[1] * (v.ndim - 1)), 0, v).astype(v.dtype)
                    for key, v in acts.items()}
            for j, r in enumerate(rows):
                replay.add({key: v[j] for key, v in {**obs, **acts, **outs}.items()}, int(r))
                step.increment()
            spent["replay"] += time.time() - began
            learnt()
        if should_log(step):
            elapsed = time.time() - wall
            logger.add(train_agg.result())
            logger.add(epstats.result(), prefix="epstats")
            logger.add(replay.stats(), prefix="replay")
            logger.add({f"seconds/{key}": value for key, value in spent.items()})
            logger.add({"seconds/wall": elapsed, "policy_calls": calls, "episodes": state["episodes"],
                        "robot_seconds": state["simulated"], "decisions_per_second": int(step) / max(elapsed, 1)})
            logger.write()
        if should_save(step):
            cp.save()
            kept.write_text(json.dumps(state))
    evaluated()
    for pipe in pipes:
        # Each worker has a reply owed (to its last act or reset).
        pipe.recv()
        pipe.send(("stop",))
    cp.save()
    kept.write_text(json.dumps(state))
    logger.close()


def evaluate_saved(args, logdir, lengths, at=None, argv=()):
    """A run's agent (its last, or the one kept at robot-seconds at) on score's arenas, at each of lengths (s), in both
    worlds; argv: dreamerv3's flags over the run's config (--jax.platform cpu)."""
    import elements
    from spider import planner2d
    config = elements.Flags(elements.Config.load(str(pathlib.Path(logdir) / "config.yaml"))).parse(argv)
    agent = make_agent(config)
    cp = elements.Checkpoint(elements.Path(logdir) / ("budget/" + at if at else "ckpt"))
    cp.agent = agent
    cp.load(keys=["agent"])
    model = planner2d.Model(args.model, args.device)
    for seconds in lengths:
        args.seconds = seconds
        for world in ("nominal", "robust"):
            fit, st, lived = evaluate(Policy(agent), args, robust=world == "robust", model=model)
            report(f"{world} {seconds:.0f} s", fit, st, lived, seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--workers", type=int, default=32, help="processes running training arenas")
    parser.add_argument("--robots", type=int, default=8, help="arenas (robots) of a worker's training episode")
    parser.add_argument("--train-seconds", type=float, default=1800.0, help="a training episode's length (s)")
    parser.add_argument("--budget", type=float, default=1.1e8, help="robot-seconds to simulate in training")
    parser.add_argument("--eval-every", type=float, default=2.75e6, help="robot-seconds between evaluations")
    parser.add_argument("--evaluate", type=lambda s: [float(x) for x in s.split(",")],
                        help="only evaluate the logdir's agent, at these lengths (s, comma-separated)")
    parser.add_argument("--at", help="with --evaluate: the agent kept at these robot-seconds (budget/'s name)")
    ours, rest = parser.parse_known_args()
    split = rest.index("--") if "--" in rest else len(rest)
    flags = rest[:split]
    args = score_args(flags)
    if ours.evaluate:
        evaluate_saved(args, ours.logdir, ours.evaluate, ours.at, rest[split + 1:])
        return
    config = dreamer_config(rest[split + 1:], ours.logdir)
    print(f"workers {ours.workers} of {ours.robots} robots, train seconds {ours.train_seconds}, budget "
          f"{ours.budget:.3g} robot-s, eval every {ours.eval_every:.3g}", flush=True)
    train(args, flags, config, ours.workers, ours.robots, ours.train_seconds, ours.budget, ours.eval_every)


if __name__ == "__main__":
    sys.exit(main())
