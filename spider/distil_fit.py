"""
How well a distilled pupil copies its teacher, by what the robot is doing (experiment 123). Records episodes as
distil's rounds do, from each run's own args.json: once with the teacher driving every robot and once with the pupil
driving every robot (the teacher still says what it would do). Then prints, for awake decisions and for asleep ones
charging and not, their share of all decisions, the share with every command within 0.1 of the teacher's (distil's
fit), the share where the pupil asks for the sleep the teacher asks for (the fourth output's sign), and how often it
asks for none where the teacher asks for it (asleep: gets up where the teacher lies on) and the other way round. A
pupil that copies well but asleep and not charging copies a teacher whose rule there reads what the pupil does not
sense (as the waiting teacher's "charged since it lay down", experiment 123). So the asleep and not charging
decisions are split again by whether the plate has charged the robot since it lay down (rebuilt from the asleep and
charging inputs, as the teacher keeps it): a pupil with --sense-charged senses it (experiment 126).

  SPIDER_FLAT=worlds/train python -m spider.distil_fit runs/exp123-PWK-s1 runs/exp118-PX-s1 [--episodes 32]

With --events it also counts, for each driver, the lying down and getting up as events in an episode (experiment 131):
the teacher's calls to get up while the robot lies (by kind: as a charge stops, the same with the plate shown within
the charging pad (the one it lies on, experiment 210), after a charge with the battery at most --teach-wait's or above
it (--teach-wait-far's where the plate lies far along its way), before any charge) and how
often the driver got up at the call's first decision, how long it lay on from it after the ones it got up late from
(till it asked to get up, died or the episode ended: alike whether the call holds, --teach-hold-rise, or not); the
teacher's calls to lie down while it is up (on its plate, elsewhere) and how often the driver lay down; the driver's
lie-downs where the teacher stays up and its rises where the teacher lies on; its lie-downs with no charge before it
got up again; its time lying and getting up (it senses itself asleep then too, but its commands are not obeyed: it lies
only till it first asks to get up) and the share of the getting up's decisions the teacher calls to lie on at; its
deaths; and its spells exploring (awake, no plate shown, a frontier left): how many, how long, the share that found a
plate, and the plates known as the episodes end (experiment 211).

With --robust SHARE its episodes have that share of robust ones (world2d.Discs) instead of the run's (distil's
--robust, by default 0.5): 0 for the nominal world alone and 1 for the robust one alone, as score has them, to see in
which world the pupil departs from its teacher (experiment 154).

With --dock it also splits the awake decisions near the plate the memory holds lit (the teacher's docking, within
NEAR_DOCK) by the plate's distance and by whether its centre is ahead of the robot or behind it, to see whether the
pupil learnt to back onto a plate it has gone past (experiment 158); and it gives the driver's stands there (STAND)
as spells, split by whether each began past its plate: how many, how long they last, how many end in its death.

With --events --stops FILE.npz it also saves, while the pupil drives, each of the teacher's calls to get up as a charge
stops: the inputs and commands there and where the pupil got up, to tell the calls it got up late from (experiment
210).

SPIDER_FLAT must be the one the runs were distilled with (their launches.txt): the map's extent is set at import.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from spider.seeds import TRAIN_END
from spider import distil, fast_reflex, planner2d, world2d


def commands(params, x, inputs, hidden, outputs):
    """The pupil's commands (robots x decisions x outputs) on these inputs, run from the start with its own hidden
    state, as distil.fit."""
    w_in, w_out = (torch.tensor(w, dtype=torch.float32) for w in distil.unpack(params, inputs, hidden, outputs))
    x = torch.tensor(x)
    state, out = torch.zeros(len(x), hidden), []
    with torch.no_grad():
        for s in range(x.shape[1]):
            state = torch.tanh(torch.cat([x[:, s], state], -1) @ w_in.T)
            out.append(torch.tanh(torch.cat([torch.ones(len(x), 1), state], -1) @ w_out.T))
    return torch.stack(out, 1).numpy()


def since(asleep, charging):
    """Whether the plate has charged the robot since it lay down, at each decision (robots x decisions, from the
    episode's start): as the waiting teacher's state[9] (fast_reflex.teach) and a pupil's --sense-charged."""
    out, held = np.zeros(asleep.shape, bool), np.zeros(len(asleep), bool)
    for s in range(asleep.shape[1]):
        held = asleep[:, s] & (charging[:, s] | held)
        out[:, s] = held
    return out


def report(name, x, y, m, out, at_sleep):
    asleep, charging = x[..., at_sleep] > 0, x[..., at_sleep + 1] > 0
    charged = since(asleep, charging)
    close = np.abs(out - y).max(-1) < 0.1
    pupil, teacher = out[..., 3] > 0, y[..., 3] > 0
    total = max(m.sum(), 1)
    for label, where in (("awake", ~asleep), ("asleep, charging", asleep & charging),
                         ("asleep, not charging", asleep & ~charging),
                         ("  after a charge", asleep & ~charging & charged),
                         ("  before any charge", asleep & ~charging & ~charged)):
        w = where & m
        n = max(w.sum(), 1)
        print(f"  {name:<14} {label:<21} {w.sum() / total:6.1%} of decisions: within 0.1 {(close & w).sum() / n:.3f}, "
              f"sleep as the teacher {((pupil == teacher) & w).sum() / n:.3f}, none where it sleeps "
              f"{(~pupil & teacher & w).sum() / n:.3f}, sleeps where it does not {(pupil & ~teacher & w).sum() / n:.3f}",
              flush=True)


# The plate's distances (m) that split the docking (dock): the teacher lies down within ON_PLATE facing the tag and
# slides on within NEAR_DOCK; the pad (planner2d's --pad) is 0.15.
DOCK = (0.0, fast_reflex.ON_PLATE, 0.15, 0.25, fast_reflex.NEAR_DOCK)


def steps(c, x):
    """How far commands c (robots x decisions x outputs) move the robot in a decision (m), and how far towards the
    centre of the plate its memory holds (the plate's bearing x[11] ahead, x[10] to the left, as fast_reflex.teach
    reads them)."""
    forward = np.where(c[..., 1] > 0, world2d.FORWARD, world2d.BACK) * c[..., 1] * world2d.DECIDE
    side = world2d.SIDE * c[..., 2] * world2d.DECIDE
    return np.hypot(forward, side), forward * x[..., 11] + side * x[..., 10]


def dock(name, x, y, m, out, at_sleep):
    """Prints, for the awake decisions with a plate the memory holds lit within NEAR_DOCK, by its distance (DOCK) and
    whether its centre is ahead of the robot or behind it: their share of all decisions, the share facing the plate's
    tag (within FACE_OK, as the teacher needs to lie down), the share with every command within 0.1 of the teacher's,
    how far the teacher's and the pupil's commands take the robot towards the plate's centre in a decision, how often
    each asks to lie down, and the share where the pupil stands (moves under 0.02 m) while its teacher moves over
    0.05 m."""
    near = (x[..., at_sleep] <= 0) & (x[..., 8] > 0) & m
    dist, behind = 4.0 * x[..., 9], x[..., 11] < 0
    facing = np.abs(np.pi * x[..., 12]) < fast_reflex.FACE_OK
    total = max(m.sum(), 1)
    close = np.abs(out - y).max(-1) < 0.1
    (moves, to_teacher), (stands, to_pupil) = steps(y, x), steps(out, x)
    still = (stands < 0.02) & (moves > 0.05)
    for lo, hi in zip(DOCK, DOCK[1:]):
        for label, where in (("ahead", ~behind), ("behind", behind)):
            w = near & (dist >= lo) & (dist < hi) & where
            n = max(w.sum(), 1)
            print(f"  {name:<14} plate {label:<6} {lo:.2f}-{hi:.2f} m {w.sum() / total:7.3%} of decisions, facing "
                  f"{(facing & w).sum() / n:.3f}: within 0.1 {(close & w).sum() / n:.3f}, towards it teacher "
                  f"{to_teacher[w].sum() / n:+.3f} m pupil {to_pupil[w].sum() / n:+.3f} m, lies down teacher "
                  f"{((y[..., 3] > 0) & w).sum() / n:.3f} pupil {((out[..., 3] > 0) & w).sum() / n:.3f}, stands "
                  f"where the teacher moves {(still & w).sum() / n:.3f}", flush=True)


def spells(flag):
    """(robot, start, end) of every run of True in flag (robots x decisions), the end exclusive."""
    out = []
    for r, row in enumerate(flag):
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        out += [(r, s, e) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
    return out


# A stand (dock's "stands"): an awake decision within NEAR_DOCK of the plate the memory holds lit whose commands move
# the robot under STAND m and do not ask it to lie down.
STAND = 0.02


def stands(x, c, m, at_sleep):
    """The driver's (commands c) spells of stands, by where each began: past its plate (its centre behind the robot,
    ON_PLATE or farther: where the teacher backs onto it) or elsewhere near it; each spell's seconds and whether the
    robot died at its end."""
    dist = 4.0 * x[..., 9]
    near = (x[..., at_sleep] <= 0) & (x[..., 8] > 0) & (dist < fast_reflex.NEAR_DOCK) & m
    still = near & (steps(c, x)[0] < STAND) & (c[..., 3] <= 0)
    past = (x[..., 11] < 0) & (dist >= fast_reflex.ON_PLATE)
    got = {"past its plate": [], "elsewhere near it": []}
    for r, s, e in spells(still):
        got["past its plate" if past[r, s] else "elsewhere near it"].append(
            ((e - s) * world2d.DECIDE, bool(e < m.shape[1] and not m[r, e])))
    return got


def show_stands(name, got, n):
    """Prints stands' spells: how many an episode, their time, how long they last and how many end in its death."""
    for label, found in got.items():
        a = np.array(found, float).reshape(-1, 2)
        t = a[:, 0] if len(a) else np.zeros(1)
        print(f"  {name:<14} stands {label:<17} {len(a) / n:6.2f} an episode, {a[:, 0].sum() / n:4.0f} s in all: "
              f"median {np.median(t):.0f} s, 90 % {np.percentile(t, 90):.0f} s, longest {t.max():.0f} s; "
              f"{int(a[:, 1].sum())} end in its death", flush=True)


# A charge that stops with the plate shown within the pad is one the robot lies on (its own, held dark and shown by
# --dark-idle once no frontier is left): the teacher calls to get up and step onto it from 0.1 to 0.15 m (past ON_PLATE),
# there to wait as the pupil does by lying on (experiment 210), so those calls are counted apart.
RISES = ("as a charge stops", "after a charge, battery at most the wait", "after a charge, battery above it",
         "before any charge", "as a charge stops, its plate shown")
LIES = ("on its plate", "elsewhere")


def lying(asleep, lies):
    """Whether the robot lies, each decision (robots x decisions): it senses itself asleep also while it gets up
    (forage2d's wake s after it asks to, its commands then not obeyed), so in each spell asleep it lies till the first
    decision it asks to get up (lies False), and gets up after it."""
    out = asleep.copy()
    for r, s, e in spells(asleep):
        up = np.flatnonzero(~lies[r, s:e])
        if len(up):
            out[r, s + up[0] + 1:e] = False
    return out


def events(x, y, m, out, at_sleep, teacher_drives, wait, pad=0.0):
    """The driver's (the teacher's, else the pupil's) lying down and getting up as events, each an episode's mean over
    the robots (see the module's --events). wait: the battery above which the teacher waits on a plate that has
    charged it (--teach-wait; above 1: never), a number or one for each decision (robots x decisions:
    --teach-wait-far's where the plate it would get up for lies far along its way). pad: the charging pad's radius (the
    calls to get up as a charge stops with the plate shown nearer are counted apart, see RISES)."""
    n = len(m)
    wait = np.broadcast_to(wait, m.shape)
    asleep, awake = (x[..., at_sleep] > 0) & m, (x[..., at_sleep] <= 0) & m
    charging = (x[..., at_sleep + 1] > 0) & m
    charged = since(x[..., at_sleep] > 0, x[..., at_sleep + 1] > 0)
    # As fast_reflex.teach reads them: whether its memory holds a plate lit, how far that plate is, the battery.
    food, dist, battery = x[..., 8] > 0, 4.0 * x[..., 9], x[..., 2]
    told = y[..., 3] > 0
    lies = told if teacher_drives else out[..., 3] > 0
    down = lying(asleep, lies)
    was = np.concatenate([np.zeros((n, 1), bool), charging[:, :-1]], 1)
    stops = down & was & ~charging
    got = {"lie-downs": (awake & lies).sum() / n, "rises": (down & ~lies).sum() / n,
           "meals": (charging & ~was).sum() / n, "stops": stops.sum() / n,
           "dry": sum(not charging[r, s:e].any() for r, s, e in spells(down)) / n,
           "awake": awake.sum() * world2d.DECIDE / n, "charging": charging.sum() * world2d.DECIDE / n,
           "after": (down & ~charging & charged).sum() * world2d.DECIDE / n,
           "before": (down & ~charging & ~charged).sum() * world2d.DECIDE / n,
           "getting up": (asleep & ~down).sum() * world2d.DECIDE / n,
           # The teacher's calls to lie on there, which the world ignores (distil --skip-rising-sleep, experiment 191).
           "told to lie getting up": (asleep & ~down & told).sum() / max((asleep & ~down).sum(), 1),
           "lie-downs where it stays up": (awake & lies & ~told).sum() / n,
           "  near its plate": (awake & lies & ~told & food & (dist < fast_reflex.NEAR_DOCK)).sum() / n,
           "rises where it lies on": (down & ~lies & told).sum() / n,
           "died": (~m[:, -1]).sum(), "died asleep": sum(asleep[r, np.flatnonzero(m[r])[-1]]
                                                         for r in np.flatnonzero(~m[:, -1] & m.any(1)))}
    calls = {kind: [] for kind in RISES}
    got["at stops"] = []
    for r, s, e in spells(down & ~told):
        kind = (RISES[4 if food[r, s] and dist[r, s] < pad else 0] if stops[r, s] else RISES[3] if not charged[r, s]
                else RISES[1 + (battery[r, s] > wait[r, s])])
        # How long it lay on from the call's first decision, till it asked to get up (or died, or the episode ended).
        late = np.argmax(np.append(~down[r, s:] | ~lies[r, s:], True))
        calls[kind].append((late == 0, late * world2d.DECIDE))
        if stops[r, s]:
            got["at stops"].append((r, s, late))
    got["rise"] = calls
    calls = {kind: [] for kind in LIES}
    for r, s, e in spells(awake & told):
        calls[LIES[0] if food[r, s] and dist[r, s] < fast_reflex.ON_PLATE else LIES[1]].append(lies[r, s:e].any())
    got["lie"] = calls
    return got


def save_stops(path, x, y, m, out, found):
    """Saves the teacher's calls to get up as a charge stops while the pupil drives (--stops, experiment 210): for each,
    the robot and decision of the call, the decisions it lay on after it (0: it got up at once; to the episode's end
    if it never did), whether it died lying, the inputs and both commands at the call and the decision before it, and
    the inputs and the pupil's commands at the decision it asked to get up at (the call's own where it never did)."""
    r, s, late = (np.array([f[i] for f in found], int).reshape(-1) for i in range(3))
    up = np.minimum(s + late, x.shape[1] - 1)
    np.savez_compressed(path, robot=r, decision=s, late=late, died=~m[r, up], x=x[r, s], x_before=x[r, s - 1],
                        teacher=y[r, s], pupil=out[r, s], pupil_before=out[r, s - 1], x_up=x[r, up],
                        pupil_up=out[r, up])
    print(f"  saved {len(r)} calls to get up as a charge stops ({int((late > 0).sum())} late) to {path}", flush=True)


def exploring(x, m, known, at_sleep):
    """The driver's spells exploring: runs of decisions awake with no plate shown and a frontier left (the way leads
    to it, as the teacher's aim then; experiment 211: the pupil's come back empty where the teacher's find a plate).
    known: the plates the memory knows after each decision. Returns the spells' count, their mean length (s), the share
    that found a plate (known grew by the decision after it), the plates found and those known as the episode ended, a robot."""
    explore = m & (x[..., at_sleep] <= 0) & (x[..., 8] <= 0) & (x[..., 17] > 0)
    lengths, found = [], []
    for r in range(len(m)):
        e = np.flatnonzero(np.diff(np.concatenate([[0], explore[r].astype(np.int8), [0]])))
        for s, t in zip(e[::2], e[1::2]):
            lengths.append(t - s)
            # A plate found shows at once: the spell ends at the decision that found it.
            found.append(int(known[r, min(t, known.shape[1] - 1)]) - int(known[r, s - 1] if s else 0))
    alive = m.sum(axis=1)
    end = known[np.arange(len(m)), np.maximum(alive - 1, 0)]
    n = len(m)
    return {"spells": len(lengths) / n, "seconds": np.mean(lengths) * world2d.DECIDE if lengths else 0.0,
            "found a plate": np.mean(np.array(found) > 0) if found else float("nan"),
            "found": sum(found) / n, "known": float(end.mean())}


def show_exploring(name, got):
    print(f"  {name:<14} exploring {got['spells']:.2f} spells an episode, {got['seconds']:.0f} s each, found a plate "
          f"in {got['found a plate']:.3f}, {got['found']:.2f} plates an episode, {got['known']:.2f} known at its end",
          flush=True)


def show(name, got, n):
    """Prints events' counts."""
    print(f"  {name:<14} an episode: {got['lie-downs']:.2f} lie-downs ({got['dry']:.2f} with no charge before it got "
          f"up), {got['rises']:.2f} rises, {got['meals']:.2f} meals, {got['stops']:.2f} charges stopped; awake "
          f"{got['awake']:.0f} s, lying charging {got['charging']:.0f} s, after a charge {got['after']:.0f} s, before "
          f"any {got['before']:.0f} s, getting up {got['getting up']:.0f} s (the teacher says lie on at "
          f"{got['told to lie getting up']:.3f} of those decisions); died {got['died']} of {n} "
          f"({got['died asleep']} asleep)", flush=True)
    for kind, calls in got["rise"].items():
        a = np.array(calls, float).reshape(-1, 2)
        late = a[a[:, 0] == 0]
        print(f"  {name:<14} the teacher gets up {kind:<41} {len(a) / n:6.2f} an episode: the driver too at once in "
              f"{a[:, 0].mean() if len(a) else float('nan'):.3f}, late {len(late) / n:.2f} an episode, lying on "
              f"{late[:, 1].mean() if len(late) else 0:.0f} s after each", flush=True)
    for kind, calls in got["lie"].items():
        print(f"  {name:<14} the teacher lies down {kind:<14} {len(calls) / n:6.2f} an episode: the driver too in "
              f"{np.mean(calls) if calls else float('nan'):.3f}", flush=True)
    print(f"  {name:<14} the driver lies down where the teacher stays up {got['lie-downs where it stays up']:.2f} an "
          f"episode ({got['  near its plate']:.2f} within {fast_reflex.NEAR_DOCK} m of its plate), gets up where it "
          f"lies on {got['rises where it lies on']:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="distil runs (with --sleep), each with its args.json and params")
    p.add_argument("--params", default="champion.npz", help="the pupil's params in each run")
    p.add_argument("--episodes", type=int, default=32, help="episodes for each driver")
    p.add_argument("--seconds", type=float, help="instead of the runs' episode length (a quick check)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--events", action="store_true", help="also count the lying down and getting up as events")
    p.add_argument("--robust", type=float, help="the share of robust episodes instead of the run's: 0 the nominal "
                                                "world alone, 1 the robust one alone")
    p.add_argument("--dock", action="store_true", help="also split the awake decisions near the plate by its distance "
                                                       "and whether it is ahead or behind")
    p.add_argument("--stops", help="with --events, save the teacher's calls to get up as a charge stops while the pupil "
                                    "drives to this .npz (see save_stops; one run only)")
    a = p.parse_args()
    if a.stops and (not a.events or len(a.runs) > 1):
        p.error("--stops needs --events and one run")
    torch.set_num_threads(a.threads)
    import numba
    numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    flat = os.environ.get("SPIDER_FLAT")
    for run in map(Path, a.runs):
        launches = run / "launches.txt"
        launched = re.findall(r"SPIDER_FLAT=(\S+)", launches.read_text()) if launches.exists() else []
        if launched and launched[-1] != flat:
            p.error(f"{run} was distilled with SPIDER_FLAT={launched[-1]}, not {flat}")
        args = argparse.Namespace(**json.loads((run / "args.json").read_text()))
        if not args.sleep:
            p.error(f"{run} has no sleep output to split by")
        args.processes = 1
        if a.seconds:
            args.seconds = a.seconds
        if a.robust is not None:
            args.robust = a.robust
        params = np.load(run / a.params)["params"]
        model = planner2d.Model(args.model)
        rules = (np.zeros(planner2d.RULES) if args.teacher == "hand"
                 else np.zeros(0) if args.teacher in ("oracle", "oracle-seen", "digest")
                 else np.load(args.teacher)["params"])
        at_sleep = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS +
                    planner2d.NEAR_INPUTS * args.near_plate)
        inputs = (at_sleep + planner2d.SLEEP_INPUTS +
                  planner2d.KNOWN_INPUTS * bool(getattr(args, "plates_known", False)) +
                  planner2d.CHARGED_INPUTS * int(getattr(args, "sense_charged", False) or 0))
        seeds = np.random.default_rng(a.seed).integers(0, TRAIN_END, a.episodes).tolist()
        print(f"{run} ({a.params}; {a.episodes} episodes of {args.seconds:.0f} s for each driver, a share "
              f"{float(args.robust):g} of them robust)", flush=True)
        for name, share in (("teacher drives", 1.0), ("pupil drives", 0.0)):
            x, _, y, m, known = distil.episodes(model, params, rules, seeds, share, args, np.random.default_rng(a.seed),
                                                known=True)
            out = commands(params, x, inputs, args.hidden, 3 + args.sleep)
            report(name, x, y, m, out, at_sleep)
            if a.dock:
                dock(name, x, y, m, out, at_sleep)
                show_stands(name, stands(x, y if share == 1.0 else out, m, at_sleep), len(m))
            if a.events:
                wait = fast_reflex.NEVER if getattr(args, "teach_wait", None) is None else args.teach_wait
                if getattr(args, "teach_wait_far", None) is not None:
                    at_way = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + 2
                    far = (x[..., 8] > 0) & (x[..., at_way] >= fast_reflex.FAR)
                    wait = np.where(far, args.teach_wait_far, wait)
                pad = getattr(args, "pad", None) or 0.0
                got = events(x, y, m, out, at_sleep, share == 1.0, wait, pad)
                show(name, got, len(m))
                show_exploring(name, exploring(x, m, known, at_sleep))
                if a.stops and share == 0.0:
                    save_stops(a.stops, x, y, m, out, got["at stops"])


if __name__ == "__main__":
    main()
