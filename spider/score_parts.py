"""Combines the parts of a score run split with --first (equal episodes each) into one line per arm.

    python -m spider.score_parts runs/exp84/*.txt

A file NAME-K.txt is part K of arm NAME when other parts of NAME are in its directory and their --each tables ran
different arenas (see spider.paired.group). Prints, nominal and robust: the score's mean and error over all the parts'
arenas, as the run unsplit would print them, from the --each tables beside the parts (NAME-K.tsv). Without them, the
mean of the parts' scores with the error sqrt(sum of err^2) / parts, which counts only the spread within the parts (for
parts of 4 arenas about a tenth too small). Then the parts' mean lived and awake time, asleep time, meals and the
chargers they were at, and the shares of the floor looked at; with the energy score (--fitness energy), also the energy
taken from the chargers, spent and given to the offspring.
"""
import re
import sys
from collections import defaultdict

import numpy as np

from spider import paired

LINE = re.compile(r"^(nominal|robust)\s+test (-?[\d.]+) ± ([\d.]+): lived (\d+) s"
                  r".*?(?:([\d.]+) meals(?: at ([\d.]+) chargers)?.*?)?awake (\d+) s, asleep (\d+) s"
                  r"(?:.*?looked at (\d+) % of the floor, (\d+) % within)?"
                  r"(?:.*?energy: took ([\d.]+) from chargers, spent ([\d.]+), ([\d.]+) to offspring)?")


def arena_scores(files):
    """{world: every arena's score} from the --each tables beside the parts, or None when a part has none."""
    tables = [path.with_suffix(".tsv") for path in files]
    if not all(table.exists() for table in tables):
        return None
    scores = defaultdict(list)
    for rows in paired.load(tables).values():
        for (world, _), row in rows.items():
            scores[world].append(row["fitness"])
    return {world: np.array(values) for world, values in scores.items()}


def main(paths=None):
    arms = defaultdict(lambda: defaultdict(list))
    tables = {}
    for arm, files in paired.group(paths or sys.argv[1:]).items():
        tables[arm] = arena_scores(files) or {}
        for path in files:
            for line in path.read_text().splitlines():
                m = LINE.match(line)
                if m:
                    arms[arm][m[1]].append([float(x) if x else np.nan for x in m.groups()[1:]])
    for arm in arms:
        for kind in ("nominal", "robust"):
            rows = np.array(arms[arm][kind])
            if not len(rows):
                continue
            scores = tables[arm].get(kind)
            if scores is not None:
                score, err = scores.mean(), scores.std() / np.sqrt(scores.size)
                count = f"{len(rows)} parts, {scores.size} arenas"
            else:
                score, err = rows[:, 0].mean(), np.sqrt((rows[:, 1] ** 2).sum()) / len(rows)
                count = f"{len(rows)} parts; the error within them only"
            lived, meals, chargers, awake, asleep, seen, fresh, taken, spent, offspring = rows[:, 2:].mean(axis=0)
            print(f"{arm:28s} {kind:7s} {score:6.2f} ± {err:4.2f} ({count}): lived {lived:4.0f} s, "
                  f"awake {awake:4.0f} s, asleep {asleep:3.0f} s; {meals:.1f} meals" +
                  (f" at {chargers:.1f} chargers" if np.isfinite(chargers) else "") +
                  f"; seen {seen:3.0f} %, fresh {fresh:3.0f} %" +
                  (f"; took {taken:.2f}, spent {spent:.2f}, offspring {offspring:.2f}" if np.isfinite(taken) else ""))


if __name__ == "__main__":
    main()
