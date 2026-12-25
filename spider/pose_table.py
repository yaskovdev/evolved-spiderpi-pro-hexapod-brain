"""
The table of pose smokes (spider.pose_error's output, runs/pose219/c-5-ARM.txt): for each arm and time, the heading off
(median / 90th percentile of its size, degrees), the share more than 45 degrees off, and the position off (median /
90th percentile, m).

    python -m spider.pose_table [--dir runs/pose219] [--prefix c-5-] ARM...
"""
import argparse
import re

import numpy as np


def rows(path):
    """{seconds: (heading off, position off)} of one smoke's output."""
    out = {}
    for line in open(path):
        m = re.match(r"\s*(\d+) s: heading off(.*) deg, position off(.*) m", line)
        if m:
            out[int(m[1])] = (np.abs(np.array(m[2].split(), float)), np.array(m[3].split(), float))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--dir", default="runs/pose219")
    p.add_argument("--prefix", default="c-5-")
    a = p.parse_args()
    width = max(len(arm) for arm in a.arms)
    for arm in a.arms:
        try:
            got = rows(f"{a.dir}/{a.prefix}{arm}.txt")
        except FileNotFoundError:
            got = {}
        cells = [f"{t}s {np.median(h):.0f}/{np.percentile(h, 90):.0f} lost {np.mean(h > 45):.0%} "
                 f"pos {np.median(x):.2f}/{np.percentile(x, 90):.2f}" for t, (h, x) in sorted(got.items()) if t >= 300]
        print(f"{arm:{width}}  " + (" | ".join(cells) or "no rows"))


if __name__ == "__main__":
    main()
