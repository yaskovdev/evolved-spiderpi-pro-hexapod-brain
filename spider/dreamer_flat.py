"""
DreamerV3 (Hafner et al. 2023, danijar/dreamerv3) in the flat world: the learned world model's step 1. Its action is
the option of spider/options.py, walk to p and stay there t, p given as an anchor the memory names (where it stands,
the frontier, or one of the plates it knows) and an offset from it, so that a plate's 0.15 m pad is one choice, not a
regression of metres; its inputs what Options.observe says (the memory's vector and its map's picture), its reward the
judge's (score's energy). No teacher, no hint: what it learns of the world is its own world model's.

The options end at different decisions for different robots, so this has its own driver (embodied.Driver steps every
env at once): the agent's policy runs over all of a batch's robots each time some ask, and the carry, the replay and
the training see only those that asked (and those whose episode ended there, as their last step).

    PYTHONPATH=.:<dreamerv3> python -m spider.dreamer_flat runs/exp93-memory/champion.npz <score's flags> \
        --logdir runs/exp269 --steps 1e6 [dreamerv3's flags: --batch_size 16 ...]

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


def merge(new, old, mask):
    """The carry of the robots in mask new, the others' kept (the carry's leaves are lists, a robot an item)."""
    import jax
    return jax.tree.map(lambda n, o: [x if k else y for x, y, k in zip(n, o, mask)], new, old,
                        is_leaf=lambda x: isinstance(x, list))


class Policy:
    """The agent as a policy for option_search.evaluate: its carry per episode (per Options), mode 'eval'."""

    def __init__(self, agent, mode="eval"):
        self.agent, self.mode = agent, mode
        self.options = None

    def __call__(self, options, ask, vector, picture):
        n = options.n
        if options is not self.options:
            self.options, self.carry = options, self.agent.init_policy(n)
            self.first = np.ones(n, bool)
        obs = blank(n)
        obs["vector"][ask], obs["image"][ask] = vector, picture
        obs["reward"][ask] = options.reward[ask]
        obs["is_first"][ask] = self.first[ask]
        carry, acts, _ = self.agent.policy(self.carry, obs, mode=self.mode)
        mask = np.zeros(n, bool)
        mask[ask] = True
        self.carry = merge(carry, self.carry, mask)
        self.first[ask] = False
        return option(vector, {k: v[ask] for k, v in acts.items()}, options, ask)


def blank(n):
    return {"vector": np.zeros((n, VECTOR), np.float32), "image": np.zeros((n, PICTURE, PICTURE, 3), np.uint8),
            "reward": np.zeros(n, np.float32), "is_first": np.zeros(n, bool), "is_last": np.zeros(n, bool),
            "is_terminal": np.zeros(n, bool)}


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


def train(args, config, robots, seconds, eval_every):
    import elements
    import embodied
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
    cp = elements.Checkpoint(logdir / "ckpt")
    cp.step, cp.agent, cp.replay = step, agent, replay
    cp.load_or_save()
    train_args = argparse.Namespace(**vars(args))
    train_args.seconds = seconds
    evaluated = -math.inf
    episode = int(step) // max(1, robots * 10)
    sim, learn = 0.0, 0.0

    def add(trans, robots_now, mask):
        nonlocal learn
        for r in np.flatnonzero(mask):
            replay.add(elements.tree.map(lambda x: x[r], trans), int(r))
            step.increment()
        began = time.time()
        if len(replay) >= batch_steps:
            for _ in range(should_train(step)):
                batch = next(stream_train)
                carry_train[0], outs, mets = agent.train(carry_train[0], batch)
                if "replay" in outs:
                    replay.update(outs["replay"])
                train_agg.add(mets, prefix="train")
        learn += time.time() - began

    while int(step) < config.run.steps:
        robust = episode % 2 == 1
        seeds = list(range(TRAIN_BASE + episode * robots, TRAIN_BASE + (episode + 1) * robots))
        episode += 1
        began = time.time()
        options = Options(Steps(train_args, seeds, robust=robust, stats=True, model=model))
        ask, _ = options.reset()
        n = options.n
        carry = agent.init_policy(n)
        first = np.ones(n, bool)
        recorded = np.zeros(n, bool)
        sim += time.time() - began
        while True:
            obs = blank(n)
            vector, picture = options.observe(ask)
            obs["vector"][ask], obs["image"][ask] = vector, picture
            obs["reward"][ask] = options.reward[ask]
            obs["is_first"][ask] = first[ask]
            mask = np.zeros(n, bool)
            mask[ask] = True
            new, acts, outs = agent.policy(carry, obs, mode="train")
            carry = merge(new, carry, mask)
            first[ask] = False
            add({**obs, **acts, **outs}, n, mask)
            began = time.time()
            options.give(ask, *option(vector, {k: v[ask] for k, v in acts.items()}, options, ask))
            ask, rewards, last, terminal = options.run()
            # Those whose episode ended here: their last step (no option follows; its action is not taken).
            ended = last & ~recorded
            if ended.any():
                robots_ended = np.flatnonzero(ended)
                obs = blank(n)
                obs["vector"][robots_ended], obs["image"][robots_ended] = options.observe(robots_ended)
                obs["reward"][ended] = rewards[ended]
                obs["is_last"][ended] = True
                obs["is_terminal"][ended] = terminal[ended]
                new, acts, outs = agent.policy(carry, obs, mode="train")
                carry = merge(new, carry, ended)
                acts = {k: v * 0 for k, v in acts.items()}
                recorded |= ended
                sim += time.time() - began
                add({**obs, **acts, **outs}, n, ended)
            else:
                sim += time.time() - began
            if options.done:
                break
        fitness, stats = options.steps.fitness, options.steps.stats
        epstats.add({"fitness": float(np.mean(fitness)), "deaths": float(np.mean(terminal)),
                     "robust": float(robust)})
        logger.add({"score": float(np.mean(fitness))}, prefix="episode")
        if should_log(step):
            logger.add(train_agg.result())
            logger.add(epstats.result(), prefix="epstats")
            logger.add(replay.stats(), prefix="replay")
            logger.add({"seconds/sim": sim, "seconds/learn": learn, "episodes": episode})
            logger.write()
        if should_save(step):
            cp.save()
        if int(step) - evaluated >= eval_every:
            evaluated = int(step)
            scores = {}
            for world in ("nominal", "robust"):
                fit, st, lived = evaluate(Policy(agent), args, robust=world == "robust", model=model)
                report(f"{world} @{int(step)}", fit, st, lived, args.seconds)
                scores[f"eval/{world}"] = float(fit.mean())
                scores[f"eval/{world}_error"] = float(fit.std() / np.sqrt(fit.size))
                scores[f"eval/{world}_deaths"] = float(np.mean(lived < args.seconds - 1))
            logger.add(scores)
            logger.write()
    cp.save()
    logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--robots", type=int, default=128, help="arenas (robots) of a training episode")
    parser.add_argument("--train-seconds", type=float, default=1800.0, help="a training episode's length (s)")
    parser.add_argument("--eval-every", type=float, default=1e5, help="option decisions between evaluations")
    ours, rest = parser.parse_known_args()
    split = rest.index("--") if "--" in rest else len(rest)
    args = score_args(rest[:split])
    config = dreamer_config(rest[split + 1:], ours.logdir)
    print(f"robots {ours.robots}, train seconds {ours.train_seconds}, eval every {ours.eval_every:.0f}", flush=True)
    train(args, config, ours.robots, ours.train_seconds, ours.eval_every)


if __name__ == "__main__":
    sys.exit(main())
