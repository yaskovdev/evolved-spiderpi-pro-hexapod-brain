"""The flat world one decision at a time (spider/steps.py): the same world as score's, to the last digit."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The home before its furniture: the pinned numbers are the brains', not the flat's.
BARE = "tests/worlds/flat.json"

# In a process of its own: the flat and the mats are fixed when spider is imported (SPIDER_FLAT, SPIDER_MATS).
CODE = r"""
import json, sys
import numpy as np
from spider import forage2d, planner2d
from spider.steps import Steps, score_args, score_seeds

class Plain:
    # The old loop's agent: forage2d.run calls it every decision.
    copies = 1
    def __init__(self, wish):
        self.wish = wish
    def __call__(self, senses):
        command = np.zeros((len(senses["battery"]), 4))
        command[:, 3] = self.wish
        return command

args = score_args(sys.argv[1:])
seeds = score_seeds(args)[0]
charge = args.start_charge or (0.6, 1.0)
out = {"start": [np.random.default_rng([s, 23]).uniform(*charge) for s in seeds], "seconds": args.seconds,
       "life": args.life, "lying": forage2d.LYING_DRAIN}
for robust in (False, True):
    for name, wish in (("still", -1.0), ("lie", 1.0)):
        stats = {}
        old = planner2d.run(planner2d.Model(args.model, args.device), None, seeds, args, robust=robust,
                            device=args.device, stats=stats, agent=Plain(wish)).ravel()
        steps = Steps(args, seeds, robust=robust)
        senses, total, decisions = steps.reset(), np.zeros(len(seeds)), 0
        while True:
            command = np.zeros((len(seeds), 4))
            command[:, 3] = wish
            senses, reward, done = steps.step(command)
            total += reward
            decisions += 1
            if done:
                break
        out[f"{name}-{robust}"] = {"old": old.tolist(), "new": steps.fitness.tolist(), "rewards": total.tolist(),
                                   "decisions": decisions, "touched": np.ravel(stats["contact_awake"]).tolist(),
                                   "hits": np.ravel(stats["hits"]).tolist()}
print(json.dumps(out))
"""


def score_flags():
    return subprocess.run(["bash", "-c", "source pc/teacher_flags.sh; echo $SCORE"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.split()


def test_still_and_lie_as_in_the_old_world():
    flags = [f for f in score_flags() if f not in ("--episodes", "64")]
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT=BARE, SPIDER_MATS="1")
    done = subprocess.run([sys.executable, "-c", CODE, "runs/exp93-memory/champion.npz", *flags, "--episodes", "8",
                           "--seconds", "900", "--threads", "1"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    start = np.array(got["start"])
    for robust in (False, True):
        still, lie = got[f"still-{robust}"], got[f"lie-{robust}"]
        for run in (still, lie):
            # The new interface is the old world: the same energy to the last digit, and a decision a second.
            assert run["new"] == run["old"]
            assert run["decisions"] == round(got["seconds"])
            # The rewards sum to the fitness.
            np.testing.assert_allclose(run["rewards"], run["new"], rtol=0, atol=1e-12)
        # score's do-nothing baselines (planner2d.score): lying at once loses what lying drains (summed step by step
        # here, so equal to rounding), standing loses the whole battery...
        np.testing.assert_allclose(lie["new"], -np.minimum(start, got["lying"] * got["seconds"] / got["life"]),
                                   rtol=0, atol=1e-12)
        # ... but for the gait's drift, which score ignores: a robot standing awake that drifts into a wall pays
        # for touching it.
        free = (np.array(still["touched"]) == 0) & (np.array(still["hits"]) == 0)
        assert free.sum() >= len(start) // 2
        assert np.array(still["new"])[free].tolist() == (-start[free]).tolist()
        assert (np.array(still["new"])[~free] < -start[~free]).all()


# The option layer (spider/options.py) under the hand control: each option's reward is what the judge counts.
OPTIONS = r"""
import json, sys
import numpy as np
from spider.option_search import HandSearch
from spider.options import Options
from spider.steps import Steps, score_args, score_seeds

args = score_args(sys.argv[1:])
seeds = score_seeds(args)[0]
out = {}
for robust in (False, True):
    options, policy = Options(Steps(args, seeds, robust=robust, stats=True)), HandSearch()
    ask, _ = options.reset()
    total, taken = np.zeros(len(seeds)), 0
    while True:
        options.give(ask, *policy(options, ask, *options.observe(ask)))
        taken += len(ask)
        ask, rewards, last, _ = options.run()
        paid = last.copy()
        paid[ask] = True
        total += np.where(paid, rewards, 0.0)
        if options.done:
            break
    out[str(robust)] = {"rewards": total.tolist(), "fitness": options.steps.fitness.tolist(), "taken": taken,
                        "taken_energy": np.ravel(options.steps.stats["taken"]).tolist()}
print(json.dumps(out))
"""


def test_options_rewards_are_the_judges():
    flags = [f for f in score_flags() if f not in ("--episodes", "64")]
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT=BARE, SPIDER_MATS="1")
    done = subprocess.run([sys.executable, "-c", OPTIONS, "runs/exp93-memory/champion.npz", *flags, "--episodes",
                           "8", "--seconds", "1800", "--threads", "1"], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    for run in got.values():
        np.testing.assert_allclose(run["rewards"], run["fitness"], rtol=0, atol=1e-9)
        # Options, not seconds: a few dozen decisions a robot in half an hour, and some charge on the plates.
        assert 8 <= run["taken"] <= 8 * 100
        assert max(run["taken_energy"]) > 0
