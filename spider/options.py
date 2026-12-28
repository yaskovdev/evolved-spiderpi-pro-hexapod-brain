"""
Decisions at the level of the map (the learned world model's action): every robot is given, when it asks, one option,
walk to the point p of the map and stay there t seconds (Sutton, Precup and Singh's options). The world under it is the
flat world one decision a second (spider/steps.py, score's world); the option's way is the memory's (memory_map.path,
with score's way settings), its steps fast_reflex.walk's, the last few decimetres a straight slide (as fast_reflex.dock
slides onto a plate), and staying is lying down there. What a robot knows is its memory (memory_map.MemoryMap: the map,
the plates seen, which it holds lit), with score's memory settings; the teacher's settings are none of it.

An option ends when the robot has stayed its t (lying from the moment it got there; t 0: once there), as a charge
stops while it lies (its plate emptied), as a plate it did not know is seen (news), when its walk takes much longer than
the way's length says (stuck: WALK_SLACK), and when the robot dies (its last option, terminal) or the episode ends (for
all at once). A p within SNAP of a plate the memory knows is that plate's centre (the policy need not hit the 0.15 m
pad); p is in metres off where the robot started, within WINDOW.

    options = Options(steps)            # steps: a Steps (spider/steps.py), its episode not started
    ask, senses = options.reset()       # ask: the robots that need an option now
    while True:
        options.give(ask, p, t)         # p: len(ask) x 2 metres, t: seconds
        ask, rewards, last, terminal = options.run()
        if options.done:
            break

rewards: what each robot's fitness grew by since its last option was given (score's energy), so a robot's rewards
over an episode sum to score's fitness of it. observe() says what each robot knows (a vector and a picture of its map;
OBSERVATION's names).
"""
import math

import numpy as np
from numba import njit, prange

from spider import forage2d, world2d
from spider.fast_reflex import NEAR_DOCK, ON_PLATE, PUSH, TOO_NEAR, heat_level, model_move, walk
from spider.memory_map import INFLATE, MemoryMap, cell, path
from spider.planner2d import BLOCKED, CELL, EXTENT, GRID, LIMIT, NOTICE, OBSTACLE, PRIOR, RADIUS, TAG_LIMIT

# p is within WINDOW metres of where the robot started on either axis (a flat of the training set is at most 10 m by
# 7, and the robot starts anywhere in it); the map's picture covers the same square, PICTURE pixels across.
WINDOW = 10.0
PICTURE = 64
# A p this near (m) a plate the memory knows is that plate; one this near the robot is where it stands.
SNAP, HERE = 0.5, 0.3
# Got there: within ON_PLATE of a plate's centre, ARRIVE of any other point.
ARRIVE = 0.2
FRONTIER_FREE = True
# A walk is stuck once it has taken WALK_SLACK times what its way's length takes at full speed, and WALK_EXTRA s more.
WALK_SLACK, WALK_EXTRA = 3.0, 20.0
# The plates in the observation (the memory's first PLATES slots; a flat of the training set has at most 5 at
# --charger-area 12).
PLATES = 8
# What each plate takes in the observation: known, x, y (off the robot, /WINDOW), lit, the wait the memory expects for
# it to relight (/RELIGHT_SCALE s), its misses, the way's length to it (/WAY_SCALE m) and its cells crossed held as
# walls (any: 1).
PLATE_INPUTS = 8
RELIGHT_SCALE, WAY_SCALE = 1200.0, 20.0
# The vector's head: battery, asleep, charging, the heat (forage2d.heat_level), overheated, the time (/the episode),
# x, y (/WINDOW), cos and sin of the heading, a frontier (any), its x, y off the robot and its way's length, the share
# of the window's floor looked at.
BODY_INPUTS = 15
VECTOR = BODY_INPUTS + PLATES * PLATE_INPUTS


@njit(cache=True, parallel=True)
def ways(grid, pos, heading, target, active, wall, margin, unknown, sight):
    """memory_map.path from each active robot's pose to its target: length (m), the turn to its first steps (rad) and
    the cells it crosses held as walls."""
    n = len(pos)
    length, turn, crossed = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    for r in prange(n):
        if active[r]:
            length[r], direction, crossed[r] = path(grid[r], pos[r, 0], pos[r, 1], target[r, 0], target[r, 1], wall,
                                                    margin, unknown, sight)
            turn[r] = (direction - heading[r] + math.pi) % (2 * math.pi) - math.pi
    return length, turn, crossed


@njit(cache=True)
def danger(grid, x, y, heading, side):
    """The map's danger at a robot's side (side 1 its left, 3 its right), as fast_reflex.step's inputs 13 to 16."""
    worst = 0.0
    for spread in (0.0, -0.4, 0.4):
        a = heading + spread + side * 0.5 * math.pi
        k, inside = cell(x + (RADIUS + 0.1) * math.cos(a), y + (RADIUS + 0.1) * math.sin(a))
        worst = max(worst, max(grid[k], 0.0) / LIMIT if inside else 1.0)
    return worst


@njit(cache=True)
def surprise(pos, heading, last_pos, last_heading, expected, gain_sums, alive):
    """fast_reflex.step's surprise: a move much shorter than the one expected marks what was in the way (the world
    angle of the move, NaN: none), and the moves that were not learn the body's gains."""
    n = len(pos)
    blocked = np.full(n, np.nan)
    for r in range(n):
        dx, dy = pos[r, 0] - last_pos[r, 0], pos[r, 1] - last_pos[r, 1]
        c, s = math.cos(last_heading[r]), math.sin(last_heading[r])
        turned = (heading[r] - last_heading[r] + math.pi) % (2 * math.pi) - math.pi
        actual = (c * dx + s * dy, -s * dx + c * dy, turned)
        e = expected[r]
        length = math.sqrt(e[0] * e[0] + e[1] * e[1])
        progress = (actual[0] * e[0] + actual[1] * e[1]) / max(length, 1e-6) ** 2
        if length > NOTICE and progress < BLOCKED:
            blocked[r] = last_heading[r] + math.atan2(e[1], e[0])
        elif alive[r]:
            for a in range(3):
                gain_sums[r, 0, a] += actual[a] * e[a]
                gain_sums[r, 1, a] += e[a] * e[a]
    return blocked


@njit(cache=True)
def expect(command, previous, temperature, overheated, gain_sums, expected, w1, b1, w2, b2, w3, b3, x_mean, x_std,
           y_mean, y_std):
    """The move each command is expected to make (fast_reflex.step's: the body's model times the gains learnt)."""
    features = np.empty(8)
    for r in range(len(command)):
        for a in range(3):
            features[a], features[3 + a] = command[r, a], previous[r, a]
        features[6], features[7] = heat_level(temperature[r]), overheated[r]
        move = model_move(features, w1, b1, w2, b2, w3, b3, x_mean, x_std, y_mean, y_std)
        for a in range(3):
            expected[r, a] = move[a] * gain_sums[r, 0, a] / gain_sums[r, 1, a]
            previous[r, a] = command[r, a]


class Options:
    """The options of steps' robots (a Steps, its args score's). relight: the wait (s) the memory expects a plate it
    found dark to take to relight (the world's: the mean refill's REAPPEAR); stay_max: the longest t."""

    def __init__(self, steps, relight=None, stay_max=600.0):
        self.steps, self.args, self.n = steps, steps.args, steps.n
        refill = tuple(getattr(self.args, "refill", None) or (600.0, 1200.0))
        self.relight = forage2d.REAPPEAR * float(np.mean(refill)) if relight is None else relight
        self.stay_max = stay_max
        self.margin = INFLATE if self.args.way_margin is None else int(self.args.way_margin)
        self.wall, self.unknown = float(self.args.wall_cost or 0), float(self.args.unknown_cost or 1)
        model = steps.model
        self.body = tuple(np.ascontiguousarray(getattr(model, key).cpu().numpy(), float) for key in
                          ("w1", "b1", "w2", "b2", "w3", "b3", "x_mean", "x_std", "y_mean", "y_std"))
        self.done = True

    def memory(self):
        a = self.args
        return MemoryMap(self.n, frontier=True, regrow=np.full(self.n, self.relight), growth=np.zeros(self.n),
                         dark_after=a.dark_after or 1, emptied=bool(a.dark_when_emptied), cone=bool(a.sonar_cone))

    def reset(self):
        """A new episode: every robot asks for its first option. Returns (ask, senses)."""
        n = self.n
        self.map = self.memory()
        self.senses = self.steps.reset()
        self.map.update(self.senses)
        self.gain_sums = np.full((n, 2, 3), PRIOR)
        self.previous, self.expected = np.zeros((n, 3)), np.zeros((n, 3))
        self.last_pos, self.last_heading = self.map.pos.copy(), self.map.heading.copy()
        self.done = False
        self.wish = -np.ones(n)
        self.target, self.plate = np.zeros((n, 2)), -np.ones(n, np.int64)
        self.stay = np.zeros(n)
        self.phase = np.zeros(n, np.int64)  # 0: asks, 1: walks, 2: stays, 3: over (dead, or the episode)
        self.began, self.lay, self.deadline = np.zeros(n), np.full(n, np.inf), np.zeros(n)
        self.charged = np.zeros(n, bool)
        self.plates = self.map.known.sum(axis=1)
        self.reward = np.zeros(n)
        self.decided = np.zeros(n, np.int64)
        self.ask = np.ones(n, bool)
        self.terminal = np.zeros(n, bool)
        return np.flatnonzero(self.ask), self.senses

    def give(self, robots, p, t):
        """The options of robots (those asked): p (len x 2, m off where each started), t (s)."""
        robots = np.asarray(robots, np.int64)
        if not self.ask[robots].all():
            raise ValueError("an option given to a robot that did not ask for one")
        p = np.clip(np.asarray(p, float).reshape(len(robots), 2), -WINDOW, WINDOW)
        t = np.clip(np.asarray(t, float).reshape(len(robots)), 0.0, self.stay_max)
        now = float(self.senses["time"])
        pos = self.map.pos
        for q, r in enumerate(robots):
            target, plate = p[q], -1
            known = np.flatnonzero(self.map.known[r])
            if len(known):
                d = np.linalg.norm(self.map.food[r, known, :2] - target, axis=1)
                if d.min() < SNAP:
                    plate = int(known[d.argmin()])
                    target = self.map.food[r, plate, :2].copy()
            if plate < 0 and np.linalg.norm(target - pos[r]) < HERE:
                target = pos[r].copy()
            self.target[r], self.plate[r], self.stay[r] = target, plate, t[q]
            self.phase[r], self.began[r], self.lay[r] = 1, now, np.inf
            self.charged[r] = False
            self.deadline[r] = np.inf
            self.reward[r] = 0.0
            self.decided[r] += 1
        # Already there and to stay: it stays from now (one lying stays down, not getting up for a decision).
        there = np.linalg.norm(pos[robots] - self.target[robots], axis=1) < np.where(self.plate[robots] >= 0, ON_PLATE,
                                                                                     ARRIVE)
        stay = robots[there & (self.stay[robots] > 0)]
        self.phase[stay], self.lay[stay] = 2, now
        self.ask[robots] = False

    def ends(self):
        """Which robots' options end at the present senses (setting ask, and phase 3 for the dead)."""
        o, now = self.senses, float(self.senses["time"])
        alive = np.asarray(o["alive"], bool)
        asleep = np.asarray(o["asleep"]) > 0
        charging = np.asarray(o["charging"]) > 0
        plates = self.map.known.sum(axis=1)
        news = plates > self.plates
        self.plates = plates
        going = (self.phase == 1) | (self.phase == 2)
        end = np.zeros(self.n, bool)
        dead = going & ~alive
        # Got there: lies down for its t (stays from the next decision).
        near = np.linalg.norm(self.map.pos - self.target, axis=1)
        there = (self.phase == 1) & alive & (near < np.where(self.plate >= 0, ON_PLATE, ARRIVE))
        quick = there & (self.stay <= 0) & (now > self.began)
        end |= quick
        settle = there & ~quick & (self.stay > 0)
        self.phase[settle], self.lay[settle] = 2, now
        # Staying: its t gone by, or its charge stopped.
        staying = (self.phase == 2) & alive
        stopped = staying & self.charged & ~charging & asleep
        self.charged |= staying & charging
        end |= staying & ((now - self.lay >= self.stay) | stopped) & (now > self.began)
        # Walking: a plate it did not know seen, or stuck.
        walking = (self.phase == 1) & alive & ~there
        end |= walking & ((news & (now > self.began)) | (now >= self.deadline))
        # Sliding onto a point (not a plate) and stopped short by what is there: as near as it gets.
        stopped = ~np.isnan(np.asarray(o.get("blocked", np.full(self.n, np.nan)), float))
        end |= walking & stopped & (self.plate < 0) & (near < NEAR_DOCK) & (now > self.began)
        end |= dead
        self.phase[end] = 0
        self.phase[dead] = 3
        self.terminal |= dead
        self.ask |= end
        # A robot dead before it was ever given an option, or between them, asks no more.
        self.phase[(self.phase == 0) & ~alive & ~self.ask] = 3
        return end

    def commands(self):
        """Every robot's command for the present decision (n x 4) from its option."""
        o = self.senses
        n = self.n
        command = np.zeros((n, 4))
        command[:, 3] = -1.0
        asleep = np.asarray(o["asleep"]) > 0
        alive = np.asarray(o["alive"], bool)
        walking = (self.phase == 1) & alive
        pos, heading = self.map.pos, self.map.heading
        offset = self.target - pos
        near = np.linalg.norm(offset, axis=1)
        far = walking & ~asleep & (near >= NEAR_DOCK)
        length, turn, _ = ways(self.map.cells, np.ascontiguousarray(pos), np.ascontiguousarray(heading),
                               np.ascontiguousarray(self.target), far, self.wall, self.margin, self.unknown,
                               self.map.flags[54] == 1)
        now = float(o["time"])
        first = walking & ~np.isfinite(self.deadline)
        self.deadline[first] = now + WALK_EXTRA + WALK_SLACK * np.where(far[first], length[first], near[first]) \
            / world2d.FORWARD
        reading = np.asarray(o["reading"], float)
        out = np.zeros(4)
        for r in np.flatnonzero(walking & ~asleep):
            if far[r]:
                walk(turn[r], out)
                command[r, :3] = out[:3]
                # fast_reflex.reflexes': an echo too near, it backs off, and the map's danger at its sides pushes it
                # sideways.
                if reading[r] < TOO_NEAR:
                    command[r, 1] = -0.5
                x, y, cells = pos[r, 0], pos[r, 1], self.map.cells[r]
                push = danger(cells, x, y, heading[r], 3) - danger(cells, x, y, heading[r], 1)
                command[r, 2] = max(-1.0, min(1.0, command[r, 2] + PUSH * push))
            else:
                # The last decimetres slid straight (fast_reflex.dock's slide), the heading kept.
                c, s = math.cos(heading[r]), math.sin(heading[r])
                ahead = (c * offset[r, 0] + s * offset[r, 1]) / (world2d.FORWARD * world2d.DECIDE)
                side = (-s * offset[r, 0] + c * offset[r, 1]) / (world2d.SIDE * world2d.DECIDE)
                scale = max(1.0, abs(ahead), abs(side))
                command[r, 1], command[r, 2] = ahead / scale, side / scale
        command[(self.phase == 2) & alive, 3] = 1.0
        self.wish = command[:, 3].copy()
        moved = command[:, :3] * (np.asarray(o["asleep"]) <= 0)[:, None] * alive[:, None]
        expect(moved, self.previous, np.asarray(o["temperature"], float), np.asarray(o["overheated"], float),
               self.gain_sums, self.expected, *self.body)
        self.last_pos, self.last_heading = self.map.pos.copy(), self.map.heading.copy()
        return command

    def run(self):
        """Runs the world until a robot asks for an option or the episode ends. Returns (ask, rewards, last,
        terminal): the robots asking, each robot's reward since its last option was given, which robots' episodes
        have ended (dead: terminal, or the episode's end) at this call."""
        if self.done:
            raise RuntimeError("run before reset, or after the episode's end")
        if self.ask.any():
            raise RuntimeError("robots still ask for options: give them first")
        before = self.terminal.copy()
        while True:
            senses, reward, done = self.steps.step(self.commands())
            self.reward += reward
            if done:
                self.done = True
                over = self.phase != 3
                self.ask[:] = False
                last = over | (self.terminal & ~before)
                self.phase[:] = 3
                return np.zeros(0, np.int64), self.reward.copy(), last, self.terminal.copy()
            blocked = surprise(np.asarray(senses["pos"], float), np.asarray(senses["heading"], float), self.last_pos,
                               self.last_heading, self.expected, self.gain_sums, np.asarray(senses["alive"], bool))
            self.senses = dict(senses, lying=self.wish, blocked=blocked)
            self.map.update(self.senses)
            self.ends()
            if self.ask.any() or (self.terminal & ~before).any():
                last = self.terminal & ~before
                self.ask &= ~self.terminal
                return np.flatnonzero(self.ask), self.reward.copy(), last, self.terminal.copy()

    def observe(self, robots=None):
        """What each robot (all, or robots) knows: vector (len x VECTOR, float32) and picture (len x PICTURE x
        PICTURE x 3, uint8: the window of its map, held as an obstacle, held free, looked at)."""
        robots = np.arange(self.n) if robots is None else np.asarray(robots, np.int64)
        o, m = self.senses, self.map
        now = float(o["time"])
        k = len(robots)
        vector = np.zeros((k, VECTOR), np.float32)
        pos, heading = m.pos[robots], m.heading[robots]
        temperature = np.asarray(o["temperature"], float)[robots]
        vector[:, 0] = np.asarray(o["battery"], float)[robots]
        vector[:, 1] = np.asarray(o["asleep"], float)[robots]
        vector[:, 2] = np.asarray(o["charging"], float)[robots]
        vector[:, 3] = (temperature - forage2d.AMBIENT) / (forage2d.HOT - forage2d.AMBIENT)
        vector[:, 4] = np.asarray(o["overheated"], float)[robots]
        vector[:, 5] = now / self.args.seconds
        vector[:, 6:8] = pos / WINDOW
        vector[:, 8], vector[:, 9] = np.cos(heading), np.sin(heading)
        # Through the class: an instance's frontier is its setting (whether it looks), which hides the method. free
        # (--frontier-free, experiment 137): the frontier borders the floor seen free, not an unknown cell by a wall.
        frontier = [MemoryMap.frontier(m, r, turn=float(self.args.frontier_turn or 0.0), margin=self.margin,
                                       unknown=self.unknown, free=FRONTIER_FREE) for r in robots]
        slots = min(PLATES, TAG_LIMIT)
        targets = np.zeros((k, slots + 1, 2))
        active = np.zeros((k, slots + 1), bool)
        for q, r in enumerate(robots):
            if frontier[q] is not None:
                targets[q, 0], active[q, 0] = frontier[q], True
            targets[q, 1:], active[q, 1:] = m.food[r, :slots, :2], m.known[r, :slots]
        flat = lambda a: np.ascontiguousarray(a.reshape(k * (slots + 1), *a.shape[2:]))
        grids = np.ascontiguousarray(np.repeat(m.cells[robots], slots + 1, axis=0))
        length, _, crossed = ways(grids, flat(np.repeat(pos[:, None], slots + 1, axis=1)),
                                  np.repeat(heading, slots + 1), flat(targets), flat(active), self.wall, self.margin,
                                  self.unknown, m.flags[54] == 1)
        length, crossed = length.reshape(k, slots + 1), crossed.reshape(k, slots + 1)
        vector[:, 10] = active[:, 0]
        vector[:, 11:13] = np.where(active[:, :1], targets[:, 0] - pos, 0.0) / WINDOW
        vector[:, 13] = np.where(active[:, 0], np.minimum(length[:, 0] / WAY_SCALE, 2.0), 0.0)
        for q, r in enumerate(robots):
            for s in range(slots):
                at = BODY_INPUTS + s * PLATE_INPUTS
                if m.known[r, s]:
                    wait = max(m.until[r, s] - now, 0.0)
                    vector[q, at:at + PLATE_INPUTS] = (
                        1.0, (m.food[r, s, 0] - pos[q, 0]) / WINDOW, (m.food[r, s, 1] - pos[q, 1]) / WINDOW,
                        float(wait <= 0.0), min(wait / RELIGHT_SCALE, 2.0), min(m.misses[r, s] / 4.0, 2.0),
                        min(length[q, s + 1] / WAY_SCALE, 2.0), float(crossed[q, s + 1] > 0))
        picture, looked = self.pictures(robots)
        vector[:, 14] = looked
        return vector, picture

    def pictures(self, robots):
        """The window of each robot's map (PICTURE x PICTURE x 3, uint8) and the share of its floor looked at."""
        m = self.map
        lo = int(round((EXTENT - WINDOW) / CELL))
        span = int(round(2 * WINDOW / CELL))
        edges = lo + (np.arange(PICTURE) * span) // PICTURE
        out = np.zeros((len(robots), PICTURE, PICTURE, 3), np.uint8)
        looked = np.zeros(len(robots))
        for q, r in enumerate(robots):
            g = m.cells[r].reshape(GRID, GRID)[lo:lo + span, lo:lo + span]
            seen = m.looked[r].reshape(GRID, GRID)[lo:lo + span, lo:lo + span]
            pool = lambda a, f: f.reduceat(f.reduceat(a, edges - lo, axis=0), edges - lo, axis=1)
            out[q, :, :, 0] = 255 * pool(g > OBSTACLE, np.maximum)
            out[q, :, :, 1] = 255 * pool(g < 0.0, np.maximum)
            out[q, :, :, 2] = 255 * pool(seen > 0, np.maximum)
            free = g < 0.0
            looked[q] = (seen[free] > 0).mean() if free.any() else 0.0
        return out, looked
