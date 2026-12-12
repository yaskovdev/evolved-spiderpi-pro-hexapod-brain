"""Where a brain touches the walls, in its own world (its run's args.json) on the test arenas, robust: by a tag
(within 1 m of one: the food or the dock) or elsewhere, in seconds an episode, and how long it spends by a tag; and
what it touches: a post (of the barrier) or the walls. python -m spider.where_touch BRAIN... ; --nominal for the
nominal world; --episodes N for score's arenas; --world BRAIN for a teacher ('oracle', 'oracle-seen'), in that brain's world."""
import argparse

import numpy as np

from spider import forage2d, planner2d, world2d

parser = argparse.ArgumentParser()
parser.add_argument("brains", nargs="+")
parser.add_argument("--nominal", action="store_true")
parser.add_argument("--episodes", type=int, help="score's arenas, this many (default: evolution's few test arenas,"
                    " on which distil picks its best round)")
parser.add_argument("--world", help="a brain whose world (args.json) a teacher is put in")
options = parser.parse_args()
seeds = (list(range(planner2d.EPISODE_BASE, planner2d.EPISODE_BASE + options.episodes)) if options.episodes
         else planner2d.TEST_SEEDS)
for brain in options.brains:
    args = planner2d.settings(options.world or brain, argparse.Namespace(brain=brain, device="cpu"))
    model = planner2d.Model(args.model, "cpu")
    _, t = planner2d.run(model, planner2d.brain_params(args), seeds, args, record=True,
                         robust=not options.nominal)
    pos, tags, alive = t["pos"], t["tags"], t["battery"] > 0
    # Tags fixed per episode (episode, tag, xy) or moving (episode, step, tag, xy).
    d = np.linalg.norm(pos[:, :, None] - (tags if tags.ndim == 4 else tags[:, None]), axis=3).min(2)
    near, touched = d < 1.0, t["touched"] & alive
    per = forage2d.DT / len(pos)
    print(f"{brain}: touching by a tag {(touched & near).sum() * per:.0f} s, elsewhere {(touched & ~near).sum() * per:.0f}"
          f" s; time by a tag {(near & alive).sum() * per:.0f} s, alive {alive.sum() * per:.0f} s (an episode)")
    # A post within this of the body's edge when it touches is what it touched; otherwise the walls.
    gap = np.where(t["radii"] > 0, np.linalg.norm(pos[:, :, None] - t["centres"], axis=3) - t["radii"], np.inf).min(2)
    post = gap < world2d.RADIUS + args.margin + 0.02
    print(f"  touching a post {(touched & post).sum() * per:.0f} s, the walls {(touched & ~post).sum() * per:.0f} s")
