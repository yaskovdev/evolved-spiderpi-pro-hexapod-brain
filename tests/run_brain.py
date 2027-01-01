"""Runs a brain for the tests in a process of its own (the map's size is fixed when spider is imported: SPIDER_FLAT),
printing its result as JSON on the last line. python tests/run_brain.py JOB, JOB a JSON dict: what ('fitness', 'stats',
'blows', 'parity', 'knows', 'remembers' or 'map'), brain (an npz or a teacher's name), world (the npz whose args.json
it runs in), seconds, seeds and set (args to override)."""
import argparse
import json
import sys

import numpy as np

from spider import planner2d


def setup(job):
    args = planner2d.settings(job.get("world", job["brain"]), argparse.Namespace(brain=job["brain"], device="cpu"))
    for key, value in job.get("set", {}).items():
        setattr(args, key, value)
    args.seconds = job["seconds"]
    return args, planner2d.Model(args.model, "cpu"), planner2d.brain_params(args)


def main():
    job = json.loads(sys.argv[1])
    args, model, params = setup(job)
    seeds = job["seeds"]
    if job["what"] == "fitness":
        result = np.asarray(planner2d.run(model, params, seeds, args)[0]).ravel().tolist()
    elif job["what"] == "stats":
        # forage2d.run's stats of each episode (e.g. awake and asleep: how long it lived).
        stats = {}
        planner2d.run(model, params, seeds, args, stats=stats)
        result = {key: np.asarray(value).ravel().tolist() for key, value in stats.items()}
    elif job["what"] == "parity":
        from spider.fast_reflex import FastReflex
        params = np.atleast_2d(params)
        hidden, occlude = getattr(args, "hidden", None), bool(getattr(args, "occlude", False))
        fast = FastReflex(model, np.repeat(params, len(seeds), 0), 1, args.life, hidden=hidden, occlude=occlude)
        torch = planner2d.Reflex(model, np.repeat(params, len(seeds), 0), 1, args.life, "cpu", hidden, occlude)
        result = [np.asarray(planner2d.run(model, params, seeds, args, agent=agent)[0]).ravel().tolist()
                  for agent in (fast, torch)]
    elif job["what"] == "knows":
        # What its map holds at the end: the oracle's posts felt and cells looked at; the reflex's cells taken, free,
        # and taken off every true surface (false walls, issue 48: fast_reflex.on_surfaces).
        params = np.atleast_2d(params)
        oracle = getattr(args, "agent", None) in planner2d.ORACLES
        agent = planner2d.make_oracle(model, params, args) if oracle else planner2d.make_reflex(
            model, params, 1, args.life, "cpu", getattr(args, "hidden", None), bool(getattr(args, "occlude", False)),
            walls=bool(getattr(args, "know_walls", False)), clean=bool(getattr(args, "clean_map", False)))
        truth = []

        class Spy:
            copies = agent.copies

            def __call__(self, o):
                if not truth:
                    truth.append(o["truth"])
                return agent(o)

        planner2d.run(model, params, seeds[:1], args, agent=Spy())
        if oracle:
            result = [int(agent.felt.sum()), int(sum((~u).sum() for u in agent.unseen.values()))]
        else:
            from spider.fast_reflex import on_surfaces
            taken = agent.grid[0] > planner2d.OBSTACLE
            on = on_surfaces(np.ascontiguousarray(truth[0]["centres"], float),
                             np.ascontiguousarray(truth[0]["radii"], float))[0]
            result = [int(taken.sum()), int((agent.grid[0] < 0).sum()), int((taken & ~on).sum())]
    elif job["what"] == "remembers":
        # What it knows of the plates after its first decision: how many, and (the reflex) how far (m) its memory
        # puts those not in sight then from where they are.
        params = np.atleast_2d(params)
        oracle = getattr(args, "agent", None) in planner2d.ORACLES
        agent = planner2d.make_oracle(model, params, args) if oracle else planner2d.make_reflex(
            model, params, 1, args.life, "cpu", getattr(args, "hidden", None), bool(getattr(args, "occlude", False)))
        first = []

        class First:
            copies = agent.copies

            def __call__(self, o):
                command = agent(o)
                if not first:
                    dock = o["truth"]["dock"][0]
                    off = np.linalg.norm(agent.food[0, :len(dock), :2] - dock, axis=1) if not oracle else np.zeros(1)
                    first.append([int(agent.known[0].sum()),
                                  float(np.max(off * (np.arange(len(off)) != o["which"][0])))])
                return command

        planner2d.run(model, params, seeds[:1], args, agent=First())
        result = first[0]
    elif job["what"] == "blows":
        # Each episode's blows as the film counts them (film2d.blows) and as score does (stats), its contacts' starts
        # slower than forage2d.HIT_SPEED, which are no blows, and those at it or faster (some merged into one blow).
        from spider import film2d, forage2d
        stats = {}
        _, track = planner2d.run(model, params, seeds, args, record=True, robust=job.get("robust", False), stats=stats)
        result = []
        for k in range(len(seeds)):
            one = {key: value[k] for key, value in track.items()}
            impact = np.asarray(one["impact"])
            first = (impact >= 0) & (np.concatenate([[-1.0], impact[:-1]]) < 0)
            result.append([int(len(film2d.blows(one))), int(np.ravel(stats["blows"])[k]),
                           int((first & (impact < forage2d.HIT_SPEED)).sum()),
                           int((first & (impact >= forage2d.HIT_SPEED)).sum())])
    else:
        # How far (m) the cells the reflex's map holds free lie from its path: the median.
        agent = planner2d.make_reflex(model, np.atleast_2d(params), 1, args.life, "cpu", getattr(args, "hidden", None))
        _, trace = planner2d.run(model, params, seeds[:1], args, record=True, agent=agent)
        path, free = trace["pos"][0], np.nonzero(agent.grid[0] < 0)[0]
        xy = np.stack([-planner2d.EXTENT + (free // planner2d.GRID + 0.5) * planner2d.CELL,
                       -planner2d.EXTENT + (free % planner2d.GRID + 0.5) * planner2d.CELL], 1)
        result = float(np.median(np.min(np.linalg.norm(xy[:, None] - path[None, ::5], axis=2), axis=1)))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
