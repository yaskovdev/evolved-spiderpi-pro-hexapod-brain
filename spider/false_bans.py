"""The plate memory's false bans (issue 50): a plate the memory holds dark (its misses rose: the robot stood on it,
facing its tag, and did not see it) while its charger was lit. Runs map_diag's batch (its arguments: planner2d film's,
with score's --episodes and --first) and prints, after map_diag's own output, the misses at lit and at dark plates and
the bans of a lit plate that lasted 60 s or more: each ends when a sighting or a meal clears the plate's misses or its
time is up; one still running at the end counts to the end. The reflex brains and their teacher only:

    SPIDER_FLAT=worlds/train/4.json python -m spider.false_bans runs/exp93-memory/champion.npz 2000002 x.png --teach
        --know-walls --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ... --episodes 16 --first 0
"""
import sys

import numpy as np

from spider import fast_reflex, forage2d, map_diag, planner2d

LONG = 60.0


class Tally:
    """Watches the memory's misses, decision by decision, against which chargers are dark."""

    def __init__(self):
        self.dark_now = None
        self.lit = self.dark = self.asleep = self.start = self.awake = None
        self.long, self.now = [], 0.0

    def camera(self, camera):
        def watched(discs, tags, normals, gone, rng):
            self.dark_now = np.array(gone, bool)
            return camera(discs, tags, normals, gone, rng)

        return watched

    def call(self, call):
        def watched(agent, o):
            before = agent.misses.copy()
            command = call(agent, o)
            self.decided(agent, o, agent.misses > before)
            return command

        return watched

    def decided(self, agent, o, rose):
        k = min(self.dark_now.shape[1], rose.shape[1])
        lit, dark = rose.copy(), rose.copy()
        lit[:, :k] &= ~self.dark_now[:, :k]
        dark[:, :k] &= self.dark_now[:, :k]
        lit[:, k:] = dark[:, k:] = False
        asleep = np.asarray(o["asleep"]) > 0 if "asleep" in o else np.zeros(len(rose), bool)
        if self.lit is None:
            self.lit, self.dark, self.asleep = (np.zeros(len(rose), int) for _ in range(3))
            self.start, self.awake = np.full(rose.shape, -1.0), np.zeros(rose.shape, bool)
        self.lit += lit.sum(1)
        self.dark += dark.sum(1)
        self.asleep += (lit.sum(1) > 0) & asleep
        self.now = float(o["time"])
        ended = (self.start >= 0) & ((agent.misses == 0) | (agent.until <= self.now))
        for r, c in zip(*np.nonzero(ended)):
            self.ban(r, c)
        for r, c in zip(*np.nonzero(lit)):
            self.start[r, c], self.awake[r, c] = self.now, not asleep[r]

    def ban(self, r, c):
        if self.now - self.start[r, c] >= LONG:
            self.long.append((int(r), int(c), float(self.start[r, c]), self.now - self.start[r, c],
                              bool(self.awake[r, c])))
        self.start[r, c] = -1

    def report(self):
        for r, c in zip(*np.nonzero(self.start >= 0)):
            self.ban(r, c)
        long = self.long
        awake = sum(x[4] for x in long)
        mean = np.mean([x[3] for x in long]) if long else 0.0
        print(f"misses at a lit plate {self.lit.sum()} (asleep {self.asleep.sum()}), at a dark one {self.dark.sum()}; "
              f"robots with a lit one {np.sum(self.lit > 0)} of {len(self.lit)}")
        print(f"lit plates held dark {LONG:g} s or more: {len(long)} (the robot awake at the miss {awake}), robots "
              f"{len(set(x[0] for x in long))}, mean {mean:.0f} s")
        print("each (robot, plate, from s, for s, awake):", [(r, c, round(t), round(d), a) for r, c, t, d, a in long])


def main():
    tally = Tally()
    forage2d.camera = tally.camera(forage2d.camera)
    fast_reflex.FastReflex.__call__ = tally.call(fast_reflex.FastReflex.__call__)
    for flag in ("--episodes", "--first"):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            map_diag.batch[flag[2:]] = int(sys.argv[i + 1])
            del sys.argv[i:i + 2]
    planner2d.film = map_diag.diagnose
    sys.argv[1:1] = ["film"]
    planner2d.main()
    tally.report()


if __name__ == "__main__":
    main()
