"""
The flat world one decision at a time, for many robots at once (the learned world model's step 1: its brain lives
outside the world). The world is forage2d.run's, through planner2d.run with planner2d score's settings: its physics,
senses, flats and judge, the very code score runs, so a brain's numbers here are score's. Its episode runs in a thread
of its own with this object as its agent: reset starts one and returns what the robots sense at the first decision,
step gives the commands of a decision and returns what they sense at the next, each robot's reward (how much the
judge's fitness, forage2d.run's score, grew since the last decision) and whether the episode is over (all robots at
once: the episodes last score's --seconds). A robot's rewards over an episode sum to the fitness score gives it.

    steps = Steps(score_args("runs/exp93-memory/champion.npz --sleep ...".split()), seeds)
    senses = steps.reset()
    while True:
        senses, reward, done = steps.step(commands)   # n x 4: turn, forward, sideways, the wish to lie (above 0)
        if done:
            break

The senses are the dict forage2d.run gives its agent (pos, heading, battery, seen, which, walls, asleep, charging,
alive, score, ...; truth only for a teacher's or a test's eyes). What the brain does with them (a memory, a map, a way)
is the brain's: the world's episode loop, the teacher and evolution's hints are not here.
"""
import queue
import sys
import threading

import numpy as np

from spider import planner2d


def score_args(argv):
    """planner2d score's settings from its command line (argv: what follows "score"), the brain's run's (its
    args.json) for any not given, as score itself takes them."""
    got = {}
    old, saved = planner2d.score, sys.argv
    planner2d.score = lambda args: got.setdefault("args", args)
    sys.argv = ["planner2d", "score", *argv]
    try:
        planner2d.main()
    finally:
        planner2d.score, sys.argv = old, saved
    args = got["args"]
    if args.threads:
        planner2d.limit_threads(args.threads)
    return planner2d.settings(args.brain, args)


def score_seeds(args):
    """score's arenas (its --first and --episodes), in its batches (planner2d.SCORE_BATCH): the world's noise comes
    from one generator a batch, so only a batch of score's gives score's numbers."""
    first = planner2d.EPISODE_BASE + args.first
    seeds = list(range(first, first + args.episodes)) if args.episodes else list(planner2d.TEST_SEEDS)
    return [seeds[i:i + planner2d.SCORE_BATCH] for i in range(0, len(seeds), planner2d.SCORE_BATCH)]


class Stop(Exception):
    """Raised in the world's thread to end an episode left unfinished."""


class Steps:
    """The robots of seeds' arenas (one robot an arena) in the world of args (score_args'), robust or nominal as
    score's two worlds; stats, record: forage2d.run's (after the episode, in stats and track)."""

    copies = 1

    def __init__(self, args, seeds, robust=False, stats=False, record=False, model=None):
        self.args, self.seeds, self.robust, self.record = args, list(seeds), robust, record
        self.model = planner2d.Model(args.model, args.device) if model is None else model
        self.want_stats = stats
        self.n = len(self.seeds)
        self.thread = None
        self.stats, self.track, self.fitness = None, None, None

    def __call__(self, senses):
        """forage2d.run's agent: hands the senses out and waits for step's commands."""
        self.out.put(("senses", senses))
        command = self.into.get()
        if command is None:
            raise Stop
        return command

    def episode(self):
        try:
            stats = {} if self.want_stats else None
            got = planner2d.run(self.model, None, self.seeds, self.args, record=self.record, robust=self.robust,
                                device=self.args.device, stats=stats, agent=self)
            fitness, track = got if self.record else (got, None)
            self.out.put(("end", (np.ravel(fitness), stats, track)))
        except Stop:
            pass
        except BaseException as error:  # handed to the caller's thread
            self.out.put(("error", error))

    def take(self):
        kind, value = self.out.get()
        if kind == "error":
            self.thread = None
            raise value
        return kind, value

    def reset(self):
        """A new episode (the same arenas: the world draws them from the seeds); returns the first decision's
        senses."""
        self.close()
        self.into, self.out = queue.Queue(1), queue.Queue(1)
        self.stats, self.track, self.fitness = None, None, None
        self.thread = threading.Thread(target=self.episode, daemon=True)
        self.thread.start()
        _, senses = self.take()
        self.score = np.array(senses["score"], float)
        return senses

    def step(self, command):
        """The commands of the decision (n x 4, or n x 5 with the camera's pan); returns the next decision's senses
        (None at the end), each robot's reward and whether the episode is over."""
        if self.thread is None:
            raise RuntimeError("step before reset, or after the episode's end")
        self.into.put(np.asarray(command, float))
        kind, value = self.take()
        if kind == "end":
            self.fitness, self.stats, self.track = value
            reward = self.fitness - self.score
            self.score = self.fitness.copy()
            self.thread.join()
            self.thread = None
            return None, reward, True
        reward = np.asarray(value["score"], float) - self.score
        self.score = np.array(value["score"], float)
        return value, reward, False

    def close(self):
        """Ends an episode left running."""
        if self.thread is not None:
            self.into.put(None)
            self.thread.join()
            self.thread = None
