"""Where a brain touches the walls, in its own world (its run's args.json) on the test arenas, robust: by a tag
(within 1 m of one: the food or the dock) or elsewhere, in seconds an episode, and how long it spends by a tag.
python -m spider.where_touch BRAIN... ; --nominal for the nominal world."""
import argparse

import numpy as np

from spider import forage2d, planner2d

parser = argparse.ArgumentParser()
parser.add_argument("brains", nargs="+")
parser.add_argument("--nominal", action="store_true")
for brain in parser.parse_args().__dict__["brains"]:
    args = planner2d.settings(brain, argparse.Namespace(brain=brain, device="cpu"))
    model = planner2d.Model(args.model, "cpu")
    _, t = planner2d.run(model, planner2d.brain_params(args), planner2d.TEST_SEEDS, args, record=True,
                         robust=not parser.parse_args().nominal)
    pos, tags, alive = t["pos"], t["tags"], t["battery"] > 0
    # Tags fixed per episode (episode, tag, xy) or moving (episode, step, tag, xy).
    d = np.linalg.norm(pos[:, :, None] - (tags if tags.ndim == 4 else tags[:, None]), axis=3).min(2)
    near, touched = d < 1.0, t["touched"] & alive
    per = forage2d.DT / len(pos)
    print(f"{brain}: touching by a tag {(touched & near).sum() * per:.0f} s, elsewhere {(touched & ~near).sum() * per:.0f}"
          f" s; time by a tag {(near & alive).sum() * per:.0f} s, alive {alive.sum() * per:.0f} s (an episode)")
