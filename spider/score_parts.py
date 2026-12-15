"""Combines the parts of a score run split with --first (equal episodes each) into one line per arm.

    python -m spider.score_parts runs/exp84/*.txt

A file NAME-K.txt is part K of arm NAME when other parts of NAME are in its directory and their --each tables ran
different arenas (see spider.paired.group). Prints, nominal and robust: the mean of the parts' scores with the error
sqrt(sum of err^2) / parts, and the parts' mean lived and awake time, asleep time, meals and the chargers they were at,
and the shares of the floor looked at; with the energy score (--fitness energy), also the energy taken from the
chargers, spent and given to the offspring.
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


def main():
    arms = defaultdict(lambda: defaultdict(list))
    for arm, files in paired.group(sys.argv[1:]).items():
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
            score, err = rows[:, 0].mean(), np.sqrt((rows[:, 1] ** 2).sum()) / len(rows)
            lived, meals, chargers, awake, asleep, seen, fresh, taken, spent, offspring = rows[:, 2:].mean(axis=0)
            print(f"{arm:28s} {kind:7s} {score:6.2f} ± {err:4.2f} ({len(rows)} parts): lived {lived:4.0f} s, "
                  f"awake {awake:4.0f} s, asleep {asleep:3.0f} s; {meals:.1f} meals" +
                  (f" at {chargers:.1f} chargers" if np.isfinite(chargers) else "") +
                  f"; seen {seen:3.0f} %, fresh {fresh:3.0f} %" +
                  (f"; took {taken:.2f}, spent {spent:.2f}, offspring {offspring:.2f}" if np.isfinite(taken) else ""))


if __name__ == "__main__":
    main()
