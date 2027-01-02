"""
Step 2 of the walking skeleton (wiki, Goals and plan): a robot that imagines before it acts. Instead of a reflex network
from the senses to the commands (spider/forage2d.py), the higher brain is

- a world model of the robot's own body, learned from its logged experience: an ensemble of small networks that predict
  what a command held for DECIDE seconds does: how far the robot moves and turns, how much battery it spends and how
  much its servos warm. Where the networks disagree the robot does not know yet: curiosity;
- a memory of the world: a map of where the sonar has found something (and where it found nothing), the cells already
  visited, and the food (tags) seen and whether it was eaten;
- a planner: every decision it samples many sequences of commands, imagines each with the model in the map, scores
  each by the drives' costs and does the first command of the best (the rest is the next decision's starting plan);
- drives: hunger (getting to remembered food), fatigue (heat), safety (bumping into what the map knows), novelty
  (unvisited cells) and curiosity (the model's disagreement), weighted by their urgency: the weights are a small
  function of the battery, the temperature and whether any food is known. Only these weights are evolved, and the
  fitness is only how long the robot lives (minus COLLISION for every second touching something): no hints.

The robot's pose is perfect odometry for now (the real robot will need the tags or the overhead camera for it).

    python -m spider.planner2d collect --data runs/planner2d-data/data.npz
    python -m spider.planner2d train --data runs/planner2d-data/data.npz --model runs/planner2d-model/model.npz
    python -m spider.planner2d evolve --run runs/planner2d-1 --model runs/planner2d-model/model.npz
    python -m spider.planner2d score runs/planner2d-1/champion.npz
    python -m spider.planner2d show runs/planner2d-1/champion.npz planner.svg
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from spider.seeds import TRAIN_END
from spider import forage2d, provenance
from spider.forage2d import DECIDE, HOT, RADIUS, heat_level
from spider.world2d import SONAR_MAX, SONAR_X, TEST_SEEDS

MEMBERS = 5
MODEL_HIDDEN = 32
# The model's inputs: the command, the previous one (the walk lags), the heat level and whether the servos are stopped;
# its outputs: the move in the body's frame at the decision (forward, left, turn), the battery spent relative to
# standing (1 standing, more walking) and the temperature's change, over DECIDE.
MODEL_INPUTS = 8
MODEL_OUTPUTS = 5
CELL = 0.1
# The map's reach from the start (m): SPIDER_EXTENT, or enough for the biggest flat (SPIDER_FLAT, see spider/flat.py).
# A whole number of the frontier's blocks (BLOCK cells): else the blocks lie half a block off from the start, and the
# same brain does differently (exp68's lost 3.5 in one arena at 15 m; at 10 and 15.2 m it does as at 2.8).
EXTENT = float(os.environ.get("SPIDER_EXTENT") or (15.2 if os.environ.get("SPIDER_FLAT") else 2.8))
GRID = round(2 * EXTENT / CELL)
FREE, OCCUPIED, LIMIT = -0.4, 2.0, 4.0
# A cell the map holds as more than this is an obstacle (OCCUPIED: one echo): the way goes round it, the camera
# stops at it.
OBSTACLE = 1.0
HORIZON = 8
SAMPLES = 128
NOISE = 0.6
DISCOUNT = 0.9
APPROACH = 0.42
# Danger: what the map knows on rings this far beyond the body (m), the nearer ones counting more.
RINGS = ((0.03, 1.0),)
STARVE = 100.0
PRICE_STEP = 1e-6  # with a budget: 590 s over it raises the price of touching by about 0.0006 a generation
# --price-control: the touching smoothed over about this many generations; the price's logarithm moves by PRICE_I a
# generation times the relative error (clipped to ±1), plus PRICE_P times it at once; never below PRICE_FLOOR.
PRICE_SMOOTH, PRICE_P, PRICE_I, PRICE_FLOOR = 20, 0.5, 0.02, 1e-3


def control_price(state, touching, budget):
    """--price-control's step: state (smoothed touching, the integral of the log price, or None at first) and the
    population's touching this generation to the new state and price. A PI controller on the log of the price, so it
    moves by percents (fast from a small price, never to below 0) on a smoothed touching, so the noise of one
    generation does not drive it; the proportional part pulls it back as soon as the touching falls, before the
    integral has wound up (40's overshoot)."""
    smoothed, integral = state
    smoothed = touching if smoothed is None else smoothed + (touching - smoothed) / PRICE_SMOOTH
    error = float(np.clip((smoothed - budget) / budget, -1.0, 1.0))
    integral += PRICE_I * error
    return (smoothed, integral), max(PRICE_FLOOR, float(np.exp(integral + PRICE_P * error)))
DRIVES = ("safety", "hunger", "heat", "effort", "novelty", "curiosity")
FEATURES = 4
# A start for evolution: safety strong, hunger growing as the battery empties, heat and effort mild, some novelty.
START = np.zeros((len(DRIVES), FEATURES))
START[:, 0] = [2.0, -1.0, 0.0, -2.0, 0.0, -1.0]
START[1, 1] = 4.0
START[2, 2] = 2.0
START[4, 3] = -1.0
PARAMETERS = START.size + 1
# The memory's slots for tags (the plates it remembers): tags past the last share it. 12: room for a flat with a charger
# per 12 m² of rooms (10 in flat 5; the world audit, experiment 129). The network senses only the nearest plate and how
# many it knows (KNOWN_SCALE), so with 4 chargers it acts as with 4 slots.
TAG_LIMIT = 12
# The reflex's network: REFLEX_HIDDEN recurrent units unless its run says otherwise (evolve's --hidden, saved in the
# run's args.json); a brain from before that has its number read from how many params it has (see layout).
REFLEX_HIDDEN = 8
REFLEX_INPUTS = 17
# The frontier: blocks of the map BLOCK cells wide that the camera has looked at less than UNLOOKED of; the reflex can
# also sense the nearest (whether any, how far, which way).
BLOCK = 4
UNLOOKED = 0.5
assert abs(EXTENT / (BLOCK * CELL) - round(EXTENT / (BLOCK * CELL))) < 1e-9, f"EXTENT {EXTENT} is not a whole number of blocks"
FRONTIER_INPUTS = 4


def with_frontier(params, hidden=None):
    """A reflex's params with zero weights from the frontier's inputs: it behaves as before until they evolve."""
    return grow(params, frontier=True, hidden=hidden)


# Forgetting: a reflex's last FORGET_PARAMETERS params are its guess of how long eaten food takes to come back (60 *
# softplus, as the planner's) and how much longer a tag found empty is given up on each time in a row: gone for regrow *
# exp(growth * misses). Zeros are memory1's fixed 42 s, whatever the misses.
FORGET_PARAMETERS = 2
GROWTH_LIMIT = 20.0


def with_forgetting(params):
    """A reflex's params with zero forgetting params: it behaves as before until they evolve."""
    return np.concatenate([params, np.zeros(FORGET_PARAMETERS)])
# A way, not a bearing: with PATH_INPUTS more inputs (after the frontier's) the reflex also senses a shortest way over
# its map to its target (the nearest food not gone, else the nearest frontier): which way its first steps go and how
# long it is. See spider/fast_reflex.py's path.
PATH_INPUTS = 3
# Near the plate (experiment 59): with NEAR_INPUTS more inputs (after the way's) the reflex also senses its nearest
# food's plate at the centimetres docking needs: where the plate is from it (ahead, left; NEAR_SCALE m to 1), how far
# it is from the tag's wall and along it from the plate (in the plate's frame), and whether the plate is within 1 m.
# Its memory has all this already (bearing and distance / 4 to the plate), but too coarse to dock 8 cm off touching.
NEAR_INPUTS = 5
NEAR_SCALE = 0.5
# Sleep (experiment 64): with SLEEP_INPUTS more inputs (after the near ones) the reflex also senses whether it is asleep
# and whether it is charging, and has a fourth output: above 0 it asks to sleep (forage2d.run's sleep).
SLEEP_INPUTS = 2
# Plates known (experiment 113): with KNOWN_INPUTS more inputs (after the sleep ones) the reflex also senses how many
# plates its memory knows, lit or dark, over KNOWN_SCALE (at most 1): the explorer teacher stops exploring once it knows
# enough (--teach-explore-until), which the pupil must sense to copy.
KNOWN_INPUTS = 1
KNOWN_SCALE = 4
# Charged since it lay down (experiment 126): with CHARGED_INPUTS more inputs (after the plates known, if any) the
# reflex also senses whether its plate has charged it since it last lay down (its battery has risen since: a body
# sense), which the teacher that waits on its plate (--teach-wait) reads: asleep and not charging, the pupil of
# experiment 123 could not tell a plate that had charged it from one that had not. As many params as the plates known
# instead, so the run says whether a reflex has it (its --sense-charged, in its args.json), not its params' number.
# --sense-charged 2 gives it twice as many: after that one, whether it was charging at the last decision, which with
# the charging sense tells a charge that has just stopped, as the teacher's own state does (experiment 209).
CHARGED_INPUTS = 1
# The hand-written baseline's settings (spider/fast_reflex.py rules).
RULES = 12


def reflex_size(frontier=False, path=False, forgetting=False, hidden=REFLEX_HIDDEN, near=False, sleep=False,
                known=False, charged=False):
    """How many params a reflex with these senses and hidden units has."""
    inputs = (REFLEX_INPUTS + FRONTIER_INPUTS * frontier + PATH_INPUTS * path + NEAR_INPUTS * near +
              SLEEP_INPUTS * sleep + KNOWN_INPUTS * known + CHARGED_INPUTS * charged)
    return hidden * (inputs + hidden) + (3 + sleep) * (hidden + 1) + FORGET_PARAMETERS * forgetting


def layout(size, hidden=None, charged=False):
    """(frontier, path, forgetting, hidden, near, sleep, known) of a reflex with size params (and hidden units, if
    known), which senses the charge since it lay down if charged (see CHARGED_INPUTS: not read from the size). A few
    sizes fit two networks (16 units and no senses beyond the forager's have as many params as 14 with them all):
    unless hidden says which, the one with REFLEX_HIDDEN units is taken, else one with a power of two."""
    fits = [(*map(bool, kind[:3]), h, bool(kind[3]), bool(kind[4]), bool(kind[5]))
            for h in ([hidden] if hidden else range(1, int(math.isqrt(size)) + 1))
            for kind in np.ndindex(2, 2, 2, 2, 2, 2)
            if not kind[5] or kind[4]
            if not charged or kind[4]
            if reflex_size(*map(bool, kind[:3]), hidden=h, near=bool(kind[3]), sleep=bool(kind[4]),
                           known=bool(kind[5]), charged=charged) == size]
    if len(fits) > 1:
        # Brains from before the plates known (experiment 113) lack it.
        fits = [f for f in fits if not f[6]] or fits
    if len(fits) > 1:
        # Brains from before the sleep (experiment 64) and the near senses (59) lack them: a size that also fits one
        # with them is theirs.
        fits = [f for f in fits if not f[5]] or fits
    if len(fits) > 1:
        fits = [f for f in fits if not f[4]] or fits
    if len(fits) > 1:
        fits = ([f for f in fits if f[3] == REFLEX_HIDDEN] or [f for f in fits if f[3] & (f[3] - 1) == 0] or fits)
    if len(fits) != 1:
        raise ValueError(f"no reflex has {size} params" + (f" and {hidden} hidden units" if hidden else "") if not fits
                         else f"{size} params fit reflexes of {[f[3] for f in fits]} hidden units: say which")
    return fits[0]


def grow(params, frontier=False, path=False, forgetting=False, hidden=None, has_hidden=None, near=False, sleep=False,
         known=False, charged=False, has_charged=False):
    """A reflex's params with zero weights from the senses it lacks of these (and zero forgetting params) and, if hidden
    is more units than it has (has_hidden, else read from its size), the new units with zero weights in and out: it
    behaves exactly as before until they evolve. sleep: also the sleep senses and output (zero: it never asks to).
    known: also the plates known (only after the sleep senses). charged: also the charge since it lay down (only after
    the sleep senses; 2: also whether it was charging at the last decision; has_charged: how many of these it has,
    which its size does not say)."""
    *has, units, has_near, has_sleep, has_known = layout(len(params), has_hidden, has_charged)
    if known and not (sleep or has_sleep):
        raise ValueError("the plates known come after the sleep senses: grow with sleep too")
    if charged and not (sleep or has_sleep):
        raise ValueError("the charge since lying down comes after the sleep senses: grow with sleep too")
    hidden = hidden or units
    if hidden < units:
        raise ValueError(f"a reflex of {units} hidden units cannot shrink to {hidden}")
    want = [a or b for a, b in zip(has, (frontier, path, forgetting))]
    inputs = (REFLEX_INPUTS + FRONTIER_INPUTS * has[0] + PATH_INPUTS * has[1] + NEAR_INPUTS * has_near +
              SLEEP_INPUTS * has_sleep + KNOWN_INPUTS * has_known + CHARGED_INPUTS * has_charged)
    k = units * (inputs + units)
    w_in = params[:k].reshape(units, inputs + units)
    w_out = params[k:k + (3 + has_sleep) * (units + 1)].reshape(3 + has_sleep, units + 1)
    if want[0] and not has[0]:
        w_in = np.insert(w_in, [REFLEX_INPUTS] * FRONTIER_INPUTS, 0.0, axis=1)
    if want[1] and not has[1]:
        at = REFLEX_INPUTS + FRONTIER_INPUTS * want[0]
        w_in = np.insert(w_in, [at] * PATH_INPUTS, 0.0, axis=1)
    if near and not has_near:
        at = REFLEX_INPUTS + FRONTIER_INPUTS * want[0] + PATH_INPUTS * want[1]
        w_in = np.insert(w_in, [at] * NEAR_INPUTS, 0.0, axis=1)
    if sleep and not has_sleep:
        at = REFLEX_INPUTS + FRONTIER_INPUTS * want[0] + PATH_INPUTS * want[1] + NEAR_INPUTS * (near or has_near)
        w_in = np.insert(w_in, [at] * SLEEP_INPUTS, 0.0, axis=1)
        w_out = np.vstack([w_out, np.zeros(units + 1)])
    if known and not has_known:
        at = (REFLEX_INPUTS + FRONTIER_INPUTS * want[0] + PATH_INPUTS * want[1] + NEAR_INPUTS * (near or has_near) +
              SLEEP_INPUTS)
        w_in = np.insert(w_in, [at] * KNOWN_INPUTS, 0.0, axis=1)
    if charged > has_charged:
        at = (REFLEX_INPUTS + FRONTIER_INPUTS * want[0] + PATH_INPUTS * want[1] + NEAR_INPUTS * (near or has_near) +
              SLEEP_INPUTS + KNOWN_INPUTS * (known or has_known) + CHARGED_INPUTS * has_charged)
        w_in = np.insert(w_in, [at] * (CHARGED_INPUTS * (charged - has_charged)), 0.0, axis=1)
    # New units: no weights in (so they stay at tanh(0) = 0), none from them to the others or to the commands.
    w_in = np.pad(w_in, ((0, hidden - units), (0, hidden - units)))
    w_out = np.pad(w_out, ((0, 0), (0, hidden - units)))
    forget = params[len(params) - FORGET_PARAMETERS:] if has[2] else np.zeros(FORGET_PARAMETERS * want[2])
    return np.concatenate([w_in.ravel(), w_out.ravel(), forget])


# Adapting to its body: the gains on the model's move (forward, left, turn) start at 1 as if after PRIOR (m or radians,
# squared) of moves; moving less than BLOCKED of a move of at least NOTICE (m) the model predicts means something is in
# the way.
PRIOR = 0.5
BLOCKED = 0.4
NOTICE = 0.06


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Model:
    """The ensemble, batched in torch: weights MEMBERS x ..., inputs and outputs normalised."""

    def __init__(self, path, device="cpu"):
        z = np.load(path)
        t = {k: torch.tensor(z[k], dtype=torch.float32, device=device) for k in z.files}
        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = (t[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
        self.x_mean, self.x_std, self.y_mean, self.y_std = t["x_mean"], t["x_std"], t["y_mean"], t["y_std"]

    def __call__(self, x):
        """x: ... x MODEL_INPUTS; returns the members' predictions, MEMBERS x ... x MODEL_OUTPUTS."""
        shape = x.shape[:-1]
        x = ((x - self.x_mean) / self.x_std).reshape(-1, MODEL_INPUTS)
        h = torch.tanh(torch.einsum("mi,kih->kmh", x, self.w1) + self.b1[:, None])
        h = torch.tanh(torch.einsum("kmi,kih->kmh", h, self.w2) + self.b2[:, None])
        y = torch.einsum("kmi,kio->kmo", h, self.w3) + self.b3[:, None]
        return (y * self.y_std + self.y_mean).reshape(MEMBERS, *shape, MODEL_OUTPUTS)


def features(command, previous, temperature, overheated):
    return torch.cat([command, previous, heat_level(temperature)[..., None], overheated[..., None]], -1)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Logger:
    """A robot that wanders at random, logging what its commands do: the world model's training data."""

    def __init__(self, copies, seed, life):
        self.copies, self.rng, self.life = copies, np.random.default_rng(seed), life
        self.last, self.rows = None, []

    def __call__(self, o):
        n = len(o["pos"])
        if self.last is not None:
            p, c = self.last
            # Only steps alive, not eating, not bumping: the model is of the free walk.
            keep = p["alive"] & o["alive"] & ~o["bumped"] & (o["battery"] <= p["battery"])
            d = o["pos"] - p["pos"]
            h = p["heading"]
            forward = np.cos(h) * d[:, 0] + np.sin(h) * d[:, 1]
            left = -np.sin(h) * d[:, 0] + np.cos(h) * d[:, 1]
            spent = (p["battery"] - o["battery"]) * self.life / DECIDE
            x = np.concatenate([c, p["previous"], heat_level(p["temperature"])[:, None],
                                p["overheated"][:, None]], 1)
            y = np.stack([forward, left, wrap(o["heading"] - h), spent, o["temperature"] - p["temperature"]], 1)
            self.rows.append(np.concatenate([x, y], 1)[keep])
        previous = self.last[1] if self.last is not None else np.zeros((n, 3))
        change = self.rng.random(n) < 0.5
        new = self.rng.uniform(-1, 1, (n, 3)) * (self.rng.random((n, 3)) < 0.7)
        new[self.rng.random(n) < 0.1] = 0
        command = np.where(change[:, None], new, previous)
        self.last = (dict(o, previous=previous * ~o["overheated"][:, None]), command * ~o["overheated"][:, None])
        return command


def collect(args):
    """Random walks in the forage world with heat; the battery lasts very long so the robots live the whole episode
    (the battery spent is logged relative to the battery's life, so the model holds for any life)."""
    out = Path(args.data)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance.record(out.parent)
    life = 1e5
    logger = Logger(args.copies, args.seed, life)
    seeds = list(np.random.default_rng(args.seed).integers(0, TRAIN_END, args.episodes))
    forage2d.run(None, 0, seeds, robust=0.5, heat=True, life=life, foods=args.foods, agent=logger,
                 seconds=args.seconds)
    data = np.concatenate(logger.rows)
    np.savez(out, data=data)
    print(f"{len(data)} transitions in {out}")


def train(args):
    z = np.load(args.data)["data"].astype(np.float32)
    x, y = torch.tensor(z[:, :MODEL_INPUTS]), torch.tensor(z[:, MODEL_INPUTS:])
    torch.manual_seed(args.seed)
    n = len(x)
    order = torch.randperm(n)
    held = order[:n // 10]
    fit = order[n // 10:]
    x_mean, x_std = x[fit].mean(0), x[fit].std(0) + 1e-6
    y_mean, y_std = y[fit].mean(0), y[fit].std(0) + 1e-6
    xn, yn = (x - x_mean) / x_std, (y - y_mean) / y_std
    shapes = [(MODEL_INPUTS, MODEL_HIDDEN), (MODEL_HIDDEN, MODEL_HIDDEN), (MODEL_HIDDEN, MODEL_OUTPUTS)]
    weights = []
    for a, b in shapes:
        weights += [torch.nn.Parameter(torch.randn(MEMBERS, a, b) / math.sqrt(a)),
                    torch.nn.Parameter(torch.zeros(MEMBERS, b))]
    optimiser = torch.optim.Adam(weights, lr=3e-3)
    # Each member its own bootstrap sample of the data.
    boot = torch.randint(0, len(fit), (MEMBERS, len(fit)))

    def forward(xb):
        w1, b1, w2, b2, w3, b3 = weights
        h = torch.tanh(torch.einsum("kmi,kih->kmh", xb, w1) + b1[:, None])
        h = torch.tanh(torch.einsum("kmi,kih->kmh", h, w2) + b2[:, None])
        return torch.einsum("kmi,kio->kmo", h, w3) + b3[:, None]

    for step in range(args.steps):
        rows = fit[boot[:, torch.randint(0, len(fit), (args.batch,))]]
        loss = ((forward(xn[rows]) - yn[rows]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step == args.steps // 2:
            for g in optimiser.param_groups:
                g["lr"] = 1e-3
        if step % 1000 == 0 or step == args.steps - 1:
            with torch.no_grad():
                p = forward(xn[held].expand(MEMBERS, -1, -1))
                error = ((p.mean(0) - yn[held]) ** 2).mean(0).sqrt()
            print(f"step {step}: loss {loss.item():.4f}, held-out error (in std) "
                  + " ".join(f"{e:.3f}" for e in error.tolist()), flush=True)
    out = Path(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance.record(out.parent)
    names = ("w1", "b1", "w2", "b2", "w3", "b3")
    np.savez(out, **{k: w.detach().numpy() for k, w in zip(names, weights)},
             x_mean=x_mean.numpy(), x_std=x_std.numpy(), y_mean=y_mean.numpy(), y_std=y_std.numpy())
    with torch.no_grad():
        p = forward(xn[held].expand(MEMBERS, -1, -1)) * y_std + y_mean
        error = (p.mean(0) - y[held]).abs().mean(0)
    print(f"held-out mean error: forward {error[0]:.4f} m, left {error[1]:.4f} m, turn {math.degrees(error[2]):.2f} "
          f"degrees, battery {error[3]:.3f} (relative), temperature {error[4]:.4f} °C per decision")


class Planner:
    """
    Every robot's memory and planner, batched in torch: params (n x PARAMETERS) are each robot's drive weights and
    its guess of how long eaten food takes to come back.
    """

    def __init__(self, model, params, copies, life, device="cpu", horizon=HORIZON, forget=False):
        self.model, self.copies, self.life, self.device = model, copies, life, device
        # For the ablations: how many decisions ahead it imagines, and whether it forgets the world (the map, the
        # cells visited, the food) at every decision, keeping only what it senses now.
        self.horizon, self.forget = horizon, forget
        n = len(params)
        t = torch.tensor(np.asarray(params), dtype=torch.float32, device=device)
        self.weights = t[:, :START.size].reshape(n, len(DRIVES), FEATURES)
        self.regrow = 60 * torch.nn.functional.softplus(t[:, START.size])
        self.grid = torch.zeros(n, GRID * GRID, device=device)
        self.visits = torch.zeros(n, GRID * GRID, device=device)
        self.food = torch.zeros(n, TAG_LIMIT, 3, device=device)
        self.known = torch.zeros(n, TAG_LIMIT, dtype=torch.bool, device=device)
        self.until = torch.zeros(n, TAG_LIMIT, device=device)
        self.misses = torch.zeros(n, TAG_LIMIT, device=device)
        self.growth = torch.zeros(n, device=device)
        self.plan = torch.zeros(n, horizon, 3, device=device)
        self.previous = torch.zeros(n, 3, device=device)
        self.battery = None
        self.gain_sums = torch.full((n, 2, 3), PRIOR, device=device)
        self.expected = None
        self.generator = torch.Generator(device=device).manual_seed(0)

    def cells(self, xy):
        """Flat indices of the cells at xy (... x 2), and whether xy is on the map."""
        ij = torch.floor((xy + EXTENT) / CELL).long()
        inside = ((ij >= 0) & (ij < GRID)).all(-1)
        ij = ij.clamp(0, GRID - 1)
        return ij[..., 0] * GRID + ij[..., 1], inside

    def gains(self):
        return self.gain_sums[:, 0] / self.gain_sums[:, 1]

    def surprise(self, pos, heading):
        """Compares the last move with the model's: the gains learn the body, and a move much shorter than expected
        marks what was in the way."""
        if self.expected is None:
            return
        last_pos, last_heading, expected = self.expected
        d = pos - last_pos
        c, s = torch.cos(last_heading), torch.sin(last_heading)
        actual = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(heading - last_heading)], -1)
        length = torch.linalg.norm(expected[:, :2], dim=-1)
        progress = (actual[:, :2] * expected[:, :2]).sum(-1) / length.clamp(min=1e-6) ** 2
        blocked = (length > NOTICE) & (progress < BLOCKED)
        free = ~blocked & self.alive
        self.gain_sums[:, 0] += free[:, None] * actual * expected
        self.gain_sums[:, 1] += free[:, None] * expected * expected
        if blocked.any():
            angle = last_heading + torch.atan2(expected[:, 1], expected[:, 0])
            spread = torch.tensor([-0.4, 0.0, 0.4], device=self.device)
            a = angle[:, None] + spread
            at = pos[:, None] + (RADIUS + 0.05) * torch.stack([torch.cos(a), torch.sin(a)], -1)
            index, inside = self.cells(at)
            self.grid.scatter_add_(1, index, OCCUPIED * (blocked[:, None] & inside).float())

    def remember(self, o, pos, heading):
        if "known" in o:
            raise NotImplementedError("tags known from the start (--know-chargers) are only the compiled reflex's "
                                      "(spider/fast_reflex.py) and the oracles'")
        n = len(pos)
        rows = torch.arange(n, device=self.device)
        self.alive = torch.tensor(o["alive"], device=self.device)
        self.surprise(pos, heading)
        # The sonar: free along the ray up to the echo, occupied at it. Without an echo nothing is marked: the echo may
        # be lost (too close, too slanted) as well as far.
        reading = torch.tensor(o["reading"], dtype=torch.float32, device=self.device)
        direction = torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        origin = pos + SONAR_X * direction
        steps = torch.arange(0.0, SONAR_MAX, CELL / 2, device=self.device)
        points = origin[:, None] + steps[None, :, None] * direction[:, None]
        index, inside = self.cells(points)
        echo = reading < SONAR_MAX - 0.1
        free = (steps[None] < reading[:, None] - CELL) & inside & echo[:, None]
        self.grid.scatter_add_(1, index, FREE * free.float())
        index, inside = self.cells(origin + reading[:, None] * direction)
        self.grid[rows, index] += OCCUPIED * (echo & inside).float()
        # Where it stands is free.
        around = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32,
                              device=self.device) * (RADIUS - CELL)
        index, inside = self.cells(pos[:, None] + around)
        self.grid.scatter_add_(1, index, 2 * FREE * inside.float())
        self.grid.clamp_(-LIMIT, LIMIT)
        index, _ = self.cells(pos)
        self.visits[rows, index] += 1
        # The food: a tag seen is remembered with its pose; one eaten (the battery jumped) or missing where it should
        # be is gone for the guessed regrowing time.
        now = o["time"]
        which = torch.tensor(o["which"], device=self.device)
        seen = which >= 0
        if seen.any():
            bearing = torch.tensor(o["bearing"], dtype=torch.float32, device=self.device)
            distance = torch.tensor(o["distance"], dtype=torch.float32, device=self.device)
            normal = torch.tensor(o["normal"], dtype=torch.float32, device=self.device)
            eye = pos + forage2d.CAMERA_X * direction
            angle = heading + bearing
            tag = eye + distance[:, None] * torch.stack([torch.cos(angle), torch.sin(angle)], -1)
            approach = tag + o.get("dock_out", APPROACH) * normal
            face = torch.atan2(-normal[:, 1], -normal[:, 0])
            k = which.clamp(0, TAG_LIMIT - 1)
            r = rows[seen]
            self.food[r, k[seen]] = torch.cat([approach, face[:, None]], -1)[seen]
            self.known[r, k[seen]] = True
            self.until[r, k[seen]] = 0
            self.misses[r, k[seen]] = 0
        battery = torch.tensor(o["battery"], dtype=torch.float32, device=self.device)
        d, err = self.to_food(pos, heading)
        d = torch.where(self.known, d, torch.full_like(d, 1e3))
        nearest = d.argmin(-1)
        # Food eaten is gone for a while, unless the world's food never runs out (a dock).
        ate = (battery > self.battery + 0.01 if self.battery is not None and o.get("vanishes", True) else
               torch.zeros_like(seen))
        there = (d.gather(1, nearest[:, None])[:, 0] < 0.25) & (err.gather(1, nearest[:, None])[:, 0] < 0.3) & ~seen
        gone = ate | there
        # Found empty where it should be (counted once a visit: while it is not yet given up on): one more miss in a
        # row; eaten: none.
        missed = there & (self.until[rows, nearest] <= now)
        self.misses[rows[missed], nearest[missed]] += 1
        self.misses[rows[ate], nearest[ate]] = 0
        factor = torch.exp((self.growth * self.misses[rows, nearest]).clamp(max=GROWTH_LIMIT))
        self.until[rows[gone], nearest[gone]] = now + (self.regrow * factor)[gone]
        self.battery = battery

    def to_food(self, pos, heading):
        """Distance (m) and heading error (radians) from pos (n x ... x 2) to every remembered food's approach."""
        shape = pos.shape[1:-1]
        food = self.food.reshape(len(pos), *([1] * len(shape)), TAG_LIMIT, 3)
        d = torch.linalg.norm(pos[..., None, :] - food[..., :2], dim=-1)
        err = wrap(heading[..., None] - food[..., 2]).abs()
        return d, err

    def drive_weights(self, battery, temperature, available):
        f = torch.stack([torch.ones_like(battery), 1 - battery, heat_level(temperature), available.float()], -1)
        return torch.nn.functional.softplus(torch.einsum("ndf,nf->nd", self.weights, f))

    @torch.no_grad()
    def __call__(self, o):
        dev = self.device
        n = len(o["pos"])
        pos = torch.tensor(o["pos"], dtype=torch.float32, device=dev)
        heading = torch.tensor(o["heading"], dtype=torch.float32, device=dev)
        temperature = torch.tensor(o["temperature"], dtype=torch.float32, device=dev)
        overheated = torch.tensor(o["overheated"], dtype=torch.float32, device=dev)
        if self.forget:
            for memory in (self.grid, self.visits, self.food, self.until, self.misses):
                memory.zero_()
            self.known.zero_()
        self.remember(o, pos, heading)
        available = self.known & (self.until <= o["time"])
        w = self.drive_weights(self.battery, temperature, available.any(-1))
        # The candidates: the last plan shifted, it with noise, and standing still.
        start = torch.cat([self.plan[:, 1:], self.plan[:, -1:]], 1)
        noise = torch.randn(n, SAMPLES, self.horizon, 3, device=dev, generator=self.generator) * NOISE
        plans = (start[:, None] + noise).clamp(-1, 1)
        plans[:, 0] = start
        plans[:, 1] = 0
        p = pos[:, None].expand(n, SAMPLES, 2)
        h = heading[:, None].expand(n, SAMPLES)
        b = self.battery[:, None].expand(n, SAMPLES)
        temp = temperature[:, None].expand(n, SAMPLES)
        stopped = overheated[:, None].expand(n, SAMPLES)
        previous = self.previous[:, None].expand(n, SAMPLES, 3)
        cost = torch.zeros(n, SAMPLES, device=dev)
        gains = self.gains()
        ring = torch.tensor([[math.cos(a), math.sin(a)] for a in np.linspace(0, 2 * math.pi, 12, False)],
                            dtype=torch.float32, device=dev)
        around = torch.cat([ring * (RADIUS + gap) for gap, _ in RINGS])
        counts = torch.tensor([weight for _, weight in RINGS], device=dev)
        for t in range(self.horizon):
            command = plans[:, :, t] * (1 - stopped)[..., None]
            y = self.model(features(command, previous, temp, stopped))
            mean, spread = y.mean(0), y.std(0)
            mean = torch.cat([mean[..., :3] * gains[:, None], mean[..., 3:]], -1)
            c, s = torch.cos(h), torch.sin(h)
            p = p + torch.stack([c * mean[..., 0] - s * mean[..., 1], s * mean[..., 0] + c * mean[..., 1]], -1)
            h = h + mean[..., 2]
            b = b - mean[..., 3].clamp(min=0) * DECIDE / self.life
            temp = temp + mean[..., 4]
            stopped = torch.where(stopped > 0, (temp > forage2d.COOLED).float(), (temp >= HOT).float())
            previous = command
            index, inside = self.cells(p[:, :, None] + around)
            occupied = (self.grid.gather(1, index.reshape(n, -1)).reshape(index.shape).clamp(min=0) / LIMIT)
            danger = torch.where(inside, occupied, torch.ones_like(occupied)).reshape(n, SAMPLES, len(RINGS), -1)
            danger = (danger.amax(-1) * counts).sum(-1)
            d, err = self.to_food(p, h)
            hunger = torch.where(available[:, None], d + 0.3 * err, torch.full_like(d, 1e3)).amin(-1)
            hunger = torch.where(available.any(-1)[:, None], hunger, torch.zeros_like(hunger))
            index, _ = self.cells(p)
            novelty = 1 / (1 + self.visits.gather(1, index))
            terms = torch.stack([danger, hunger, (temp - (HOT - 10)).clamp(min=0) / 10, command.abs().amax(-1),
                                 -novelty, -spread[..., :3].sum(-1)], -1)
            cost += DISCOUNT ** t * (torch.einsum("nsd,nd->ns", terms, w) + STARVE * (b <= 0).float())
        best = cost.argmin(1)
        rows = torch.arange(n, device=dev)
        self.plan = plans[rows, best]
        command = self.plan[:, 0] * (1 - overheated)[:, None]
        move = self.model(features(command, self.previous, temperature, overheated)).mean(0)[:, :3] * gains
        self.expected = (pos, heading, move)
        self.previous = command
        return command.cpu().numpy()


class Reflex(Planner):
    """
    The ablation that keeps the memory but not the imagination: the planner's memory (the map with surprise, the food,
    the body's gains), read by a small recurrent network (of hidden units if given, else as many as its params' number
    says: REFLEX_HIDDEN as the reflex forager's unless evolved with more) that gives the commands at once. Its senses:
    the forager's (sonar, battery, heat, the tag seen), whether it is overheated, the nearest remembered food that is
    not gone (whether any, how far, which way, how far off its heading the robot would stand), and what the map knows a
    little beyond the body ahead, left, behind and right. With reflex_size(frontier=True) params, also the nearest
    frontier: the nearest block of the map the camera has hardly looked at. With FORGET_PARAMETERS more, it evolves its
    forgetting too.
    """

    def __init__(self, model, params, copies, life, device="cpu", hidden=None, occlude=False):
        params = np.asarray(params)
        self.occlude = occlude
        super().__init__(model, np.zeros((len(params), PARAMETERS)), copies, life, device)
        self.frontier, self.path, self.forgetting, hidden, near, sleep, known = layout(params.shape[1], hidden)
        if near or sleep or known:
            raise NotImplementedError("the near-plate senses (NEAR_INPUTS) are only the compiled reflex's "
                                      "(spider/fast_reflex.py)")
        inputs = REFLEX_INPUTS + FRONTIER_INPUTS * self.frontier + PATH_INPUTS * self.path
        t = torch.tensor(params, dtype=torch.float32, device=device)
        if self.forgetting:
            self.regrow = 60 * torch.nn.functional.softplus(t[:, -2])
            self.growth = t[:, -1].clone()
            t = t[:, :-FORGET_PARAMETERS]
        k = hidden * (inputs + hidden)
        self.w_in = t[:, :k].reshape(-1, hidden, inputs + hidden)
        self.w_out = t[:, k:].reshape(-1, 3, hidden + 1)
        self.h = torch.zeros(len(params), hidden, device=device)
        self.looked = torch.zeros(len(params), GRID * GRID, device=device)
        blocks = (torch.arange(GRID // BLOCK, device=device) + 0.5) * BLOCK * CELL - EXTENT
        self.blocks = torch.stack(torch.meshgrid(blocks, blocks, indexing="ij"), -1).reshape(-1, 2)
        # Sums a row or column of cells into its blocks: the map's share looked at, block by block, is two products.
        self.summing = (torch.arange(GRID, device=device)[None] // BLOCK ==
                        torch.arange(GRID // BLOCK, device=device)[:, None]).float()

    def nearest_frontier(self, pos, heading):
        """Marks what the camera looks at now (its field to its reach, through anything: looking at a wall checks it
        for tags; with occlude only up to and with the first cell its map holds as an obstacle, not the room behind it)
        and gives whether a frontier is
        left, the distance to the nearest and its bearing."""
        n = len(pos)
        angles = heading[:, None] + torch.linspace(-forage2d.FIELD, forage2d.FIELD, 7, device=self.device)
        eye = pos + forage2d.CAMERA_X * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        steps = torch.arange(0.0, forage2d.TAG_REACH, CELL / 2, device=self.device)
        points = eye[:, None, None] + steps[None, None, :, None] * \
            torch.stack([torch.cos(angles), torch.sin(angles)], -1)[:, :, None]
        index, inside = self.cells(points.reshape(n, -1, 2))
        wall = ((self.grid.gather(1, index) > OBSTACLE) & inside).reshape(n, len(angles[0]), -1).int()
        seen = (wall.cumsum(-1) - wall == 0).reshape(n, -1) | (not self.occlude)
        self.looked.scatter_(1, index, torch.maximum(self.looked.gather(1, index), (inside & seen).float()))
        share = (self.summing @ self.looked.reshape(n, GRID, GRID) @ self.summing.T).reshape(n, -1) / BLOCK ** 2
        d = torch.linalg.norm(self.blocks[None] - pos[:, None], dim=-1)
        d = torch.where(share < UNLOOKED, d, torch.full_like(d, 1e3))
        nearest, k = d.min(-1)
        v = self.blocks[k] - pos
        self.frontier_at = self.blocks[k]
        return (nearest < 1e3).float(), nearest.clamp(max=4), wrap(torch.atan2(v[:, 1], v[:, 0]) - heading)

    @torch.no_grad()
    def __call__(self, o):
        dev = self.device
        n = len(o["pos"])
        if "walls" in o:
            raise NotImplementedError("the camera's walls (--camera-walls) are only the compiled reflex's")
        pos = torch.tensor(o["pos"], dtype=torch.float32, device=dev)
        heading = torch.tensor(o["heading"], dtype=torch.float32, device=dev)
        temperature = torch.tensor(o["temperature"], dtype=torch.float32, device=dev)
        overheated = torch.tensor(o["overheated"], dtype=torch.float32, device=dev)
        self.remember(o, pos, heading)
        available = self.known & (self.until <= o["time"])
        d, err = self.to_food(pos, heading)
        d = torch.where(available, d, torch.full_like(d, 1e3))
        k = d.argmin(-1)
        rows = torch.arange(n, device=dev)
        any_food = available.any(-1).float()
        target = self.food[rows, k]
        v = target[:, :2] - pos
        towards = wrap(torch.atan2(v[:, 1], v[:, 0]) - heading)
        face = wrap(target[:, 2] - heading)
        angles = heading[:, None, None] + torch.tensor([0.0, -0.4, 0.4], device=dev)[None, :, None] + \
            torch.tensor([0.0, 0.5, 1.0, 1.5], device=dev)[None, None, :] * math.pi
        at = pos[:, None, None] + (RADIUS + 0.1) * torch.stack([torch.cos(angles), torch.sin(angles)], -1)
        index, inside = self.cells(at)
        occupied = self.grid.gather(1, index.reshape(n, -1)).reshape(index.shape).clamp(min=0) / LIMIT
        danger = torch.where(inside, occupied, torch.ones_like(occupied)).amax(1)
        seen = torch.tensor(o["seen"], dtype=torch.float32, device=dev)
        bearing = torch.tensor(o["bearing"], dtype=torch.float32, device=dev)
        distance = torch.tensor(o["distance"], dtype=torch.float32, device=dev)
        reading = torch.tensor(o["reading"], dtype=torch.float32, device=dev)
        x = torch.cat([torch.stack([torch.ones(n, device=dev), reading / SONAR_MAX, self.battery,
                                    heat_level(temperature), overheated, seen, seen * bearing / forage2d.FIELD,
                                    seen * distance / forage2d.REACH, any_food,
                                    any_food * d.gather(1, k[:, None])[:, 0].clamp(max=4) / 4,
                                    any_food * torch.sin(towards), any_food * torch.cos(towards),
                                    any_food * face / math.pi], -1), danger], -1)
        if self.frontier:
            left, far, way = self.nearest_frontier(pos, heading)
            x = torch.cat([x, torch.stack([left, left * far / 4, left * torch.sin(way),
                                           left * torch.cos(way)], -1)], -1)
        if self.path:
            from spider import fast_reflex
            goal = torch.where(any_food[:, None] > 0, target[:, :2],
                               self.frontier_at if self.frontier else target[:, :2])
            has = (any_food > 0) | (left > 0) if self.frontier else any_food > 0
            way = fast_reflex.paths(self.grid.cpu().numpy().astype(float), pos.cpu().numpy().astype(float),
                                    heading.cpu().numpy().astype(float), goal.cpu().numpy().astype(float),
                                    has.cpu().numpy(), fast_reflex.WAY_SIGHT)
            x = torch.cat([x, torch.tensor(way, dtype=torch.float32, device=dev)], -1)
        x = torch.cat([x, self.h], -1)
        self.h = torch.tanh(torch.einsum("nij,nj->ni", self.w_in, x))
        command = torch.tanh(torch.einsum("nij,nj->ni", self.w_out, torch.cat([torch.ones(n, 1, device=dev),
                                                                               self.h], -1)))
        command = command * (1 - overheated)[:, None]
        move = self.model(features(command, self.previous, temperature, overheated)).mean(0)[:, :3] * self.gains()
        self.expected = (pos, heading, move)
        self.previous = command
        return command.cpu().numpy()


def reflex_of(model, params, copies, args, device="cpu", teach=False):
    """make_reflex with the reflex's settings in args (evolve's and score's flags; distil's too)."""
    return make_reflex(model, params, copies, args.life, device, getattr(args, "hidden", None),
                       bool(getattr(args, "occlude", False)), teach, bool(getattr(args, "sonar_cone", False)),
                       bool(getattr(args, "know_walls", False)), int(getattr(args, "wall_cost", 0) or 0),
                       int(getattr(args, "dark_after", 1) or 1), bool(getattr(args, "dark_when_emptied", False)),
                       bool(getattr(args, "clean_map", False)), getattr(args, "way_margin", None),
                       int(getattr(args, "unknown_cost", 1) or 1), getattr(args, "teach_explore", None),
                       float(getattr(args, "frontier_turn", 0.0) or 0.0), getattr(args, "teach_explore_until", None),
                       dark=getattr(args, "dark_below", None), fed=getattr(args, "teach_explore_fed", None),
                       fed_until=getattr(args, "teach_explore_fed_until", None), wait=getattr(args, "teach_wait", None),
                       dark_fed=getattr(args, "dark_fed", None),
                       keep_relight=bool(getattr(args, "keep_relight", False)),
                       reach=bool(getattr(args, "frontier_reach", False)),
                       charged=int(getattr(args, "sense_charged", False) or 0),
                       hold=int(getattr(args, "teach_hold_rise", 0) or 0),
                       free=bool(getattr(args, "frontier_free", False)),
                       face=bool(getattr(args, "frontier_face", False)),
                       face_price=float(getattr(args, "face_price", 0.0) or 0.0),
                       depth=float(getattr(args, "occlude_depth", 0.0) or 0.0),
                       known=bool(getattr(args, "occlude_known", False)),
                       through=float(getattr(args, "occlude_wall", 0.0) or 0.0),
                       camera_margin=float(getattr(args, "camera_margin", 0.0) or 0.0),
                       look_near=bool(getattr(args, "look_near", False)),
                       stay=getattr(args, "teach_stay", None),
                       relight=float(getattr(args, "dark_relight", 0.0) or 0.0),
                       afford=bool(getattr(args, "dark_afford", False)),
                       reserve=getattr(args, "dark_reserve", None), lit_afford=getattr(args, "lit_afford", None),
                       dark_idle=bool(getattr(args, "dark_idle", False)), dark_hold=getattr(args, "dark_hold", None),
                       lasts=getattr(args, "dark_lasts", None), patience=getattr(args, "explore_patience", None),
                       early=getattr(args, "dark_early", None), last=getattr(args, "dark_last", None),
                       last_relight=getattr(args, "dark_last_relight", None),
                       reserve_any=getattr(args, "dark_reserve_any", None),
                       know_relight=bool(getattr(args, "know_relight", False)),
                       dark_lying=bool(getattr(args, "dark_lying", False)),
                       map_forget=getattr(args, "map_forget", None),
                       fallback=bool(getattr(args, "frontier_fallback", False)),
                       lit_explore=getattr(args, "lit_explore", None),
                       border=bool(getattr(args, "frontier_border", False)),
                       renew=getattr(args, "frontier_renew", None),
                       reopen=bool(getattr(args, "frontier_reopen", False)),
                       lit_price=getattr(args, "lit_afford_price", None), walk_gain=getattr(args, "walk_gain", None),
                       renew_way=getattr(args, "frontier_renew_way", None),
                       face_until=getattr(args, "face_until", None),
                       face_way=getattr(args, "face_way", None), wait_far=getattr(args, "teach_wait_far", None),
                       glance=getattr(args, "glance", None),
                       glance_every=float(getattr(args, "glance_every", 0.0) or 0.0), pan=getattr(args, "pan", None),
                       look_reach=getattr(args, "look_reach", None),
                       lie_within=getattr(args, "teach_lie_within", None))


def make_reflex(model, params, copies, life, device="cpu", hidden=None, occlude=False, teach=False, cone=False,
                walls=False, wall=0, dark_after=1, emptied=False, clean=False, margin=None, unknown=1, explore=None,
                turn=0.0, until=None, dark=None, fed=None, fed_until=None, wait=None, dark_fed=None,
                keep_relight=False, reach=False, charged=False, hold=0, free=False, depth=0.0, known=False,
                through=0.0, camera_margin=0.0, stay=None, relight=0.0, afford=False, reserve=None, lit_afford=None,
                dark_idle=False, face=False, face_price=0.0, dark_hold=None, lasts=None, patience=None, early=None,
                fallback=False, lit_explore=None, border=False, renew=None, reopen=False, lit_price=None,
                renew_way=None, face_until=None, face_way=None, look_near=False, wait_far=None, walk_gain=None,
                glance=None, glance_every=0.0, pan=None, look_reach=None, last=None, last_relight=None,
                reserve_any=None, know_relight=False, lie_within=None, dark_lying=False, map_forget=None):
    """A Reflex (of hidden units, if known; else read from the params' number); on the CPU the compiled one
    (spider/fast_reflex.py) when numba is installed. RULES params are the hand-written baseline's (experiment 8), which
    only the compiled one has. occlude: see Reflex.nearest_frontier. teach: the digest teacher (issue 42,
    fast_reflex.teach) acts instead, reading the inputs the network of the params would read (only their memory's
    params count). cone: the map takes the sonar by its cone (fast_reflex.cone, issue 48; only the compiled one).
    walls: the map starts with the true walls (fast_reflex.know_walls; only the compiled one). wall: the way's wall
    cost (fast_reflex.path, issue 49; only the compiled one). dark_after: the decisions in a row its memory needs on a
    plate without seeing its tag to hold it dark (fast_reflex.step, issue 50; above 1 only the compiled one). emptied:
    its memory also holds a plate dark once its charge stops while it still asks to sleep on it (fast_reflex.step,
    issue 50; only the compiled one). clean: its map never holds a cell off every true surface as more than unknown
    (fast_reflex.on_surfaces, issue 48; a diagnostic; only the compiled one). margin: how many cells round an obstacle
    its way holds as near it (fast_reflex.path; None: fast_reflex.INFLATE; only the compiled one). unknown: what a step
    of its way into a cell its map holds no evidence of costs, in free steps (fast_reflex.path, issue 49; above 1 only
    the compiled one). explore: with teach, the battery above which the teacher explores rather than waits
    (fast_reflex.teach; None: never). turn: the metres a radian off the heading adds to a frontier block's distance
    (fast_reflex.step; only the compiled one). until: with teach, the plates known that stop the teacher's exploring
    (fast_reflex.teach; None: never). dark: with its battery below this and no plate its memory holds lit, its senses
    show the plates the memory holds dark (as the explorer teacher's, whose explore sets them: a pupil of that teacher
    learnt with them; experiment 116; None: never; only the compiled one). fed, fed_until: with teach, a second battery
    above which the teacher explores and the plates known that stop it (fast_reflex.teach; experiment 120). wait: with
    teach, the battery above which the teacher waits on a plate that charged it for that plate to relight
    (fast_reflex.teach; None: never). dark_fed: (battery, plates): below that battery, once its memory knows that many
    plates, its senses show the plates the memory holds dark too (the teacher exploring fed goes back to a plate as it
    gets hungry, and its pupil learns with them; experiment 121; None: never; only the compiled one). keep_relight: a
    plate its memory finds dark while it already holds it dark keeps the relight expected, rather than starting the
    wait again (fast_reflex.step; experiment 121's check; only the compiled one). reach: the frontier is the unlooked
    cell cheapest to walk to over the map, not the nearest block as the crow flies (fast_reflex.reach, issue 55; only
    the compiled one). charged: its params sense the charge since it lay down (CHARGED_INPUTS; only the compiled
    one). hold: with teach, for how many decisions after a charge stops the teacher holds its call to get up made
    then (fast_reflex.teach; experiment 131; 0: none). free: with reach, the way to the frontier goes on only from
    cells the map holds free (fast_reflex.reach; experiment 137; only the compiled one). depth: with occlude, how far
    (m) the camera's look goes on past the first cell its map holds as an obstacle (fast_reflex.look; experiment 139;
    only the compiled one, and not the hand-written baseline's, which has no frontier). known: with depth, past that
    cell the look goes on only over cells the map knows, to the first it knows nothing of (fast_reflex.look;
    experiment 140; only the compiled one). through: with known, how far (m) past that cell the look first goes on
    over any cells, a wall's thickness (fast_reflex.look; experiment 142; only the compiled one). camera_margin: the
    camera's reading over 1 + this is as far as its map takes the floor free, and a ray that reads no wall looks only
    that far (fast_reflex.camera_ray, fast_reflex.look; issue 57; only the compiled one, like the camera's walls).
    look_near: with the world's camera near limit (--camera-near), a ray at that limit looks no farther
    (fast_reflex.step; experiment 181; only the compiled one). look_reach: the metres (at most forage2d.TAG_REACH)
    within which the brain takes the camera to read the tags: its look, the walls it faces and its glances go no
    farther (fast_reflex.step; experiment 194; None: TAG_REACH; only the compiled one). stay: with teach, the battery
    below which the teacher, lying on a plate, gets up for no plate held lit 4 m or farther (fast_reflex.teach;
    experiment 143; None: never). relight: with dark or dark_fed (or, teaching, explore), the seconds of lying a metre
    walked is worth: of the plates held dark its senses show the one cheapest to eat from,
    the walk and the wait left on arrival, not the nearest (fast_reflex.step; experiment 145; 0: the nearest; only the
    compiled one). afford: with relight, the nearest of them whose cost its battery lasts lying, the cheapest only if
    it lasts none (fast_reflex.step; experiment 145; only the compiled one). reserve: with dark_fed, the battery to
    spare over the walk to the nearest plate held dark and the wait there for its relight, below which its senses show
    the plates held dark (rather than below dark_fed's battery) and, teaching, above which the teacher explores fed
    (rather than above fed; fast_reflex.step; experiment 148; None: dark_fed's and fed; only the compiled one).
    reserve_any: the battery to spare over the walk to the nearest plate held dark and the wait there for its relight,
    below which, holding no plate lit, its senses show the plates held dark too, at any count of plates known
    (fast_reflex.step; experiment 203; None: never; only the compiled one).
    lit_afford: the battery to spare over a walk to a plate held lit, lying on a plate it knows, without which its
    senses do not show that plate (fast_reflex.step; experiment 148; None: they always do; only the compiled one),
    lit_price seconds of lying a metre of that walk as the crow flies (experiment 172; None: fast_reflex.WALK).
    walk_gain: the forward gain the gains learn in the world whose walks set fast_reflex.WALK and PACE: each robot
    prices its walks at its own pace, WALK, PACE and the prices a metre of relight and lit_price times the square of
    walk_gain over its forward gain learnt (fast_reflex.step; experiment 186; None: at WALK and PACE; only the
    compiled one).
    dark_idle: with the frontier sensed, once none is left its senses show the plates held dark at any battery
    (fast_reflex.step; experiment 149; only the compiled one). face: with reach, the camera faces the map's walls and
    a viewpoint of a wall's side not faced is frontier too (fast_reflex.FACE_RAYS; issue 53; only the compiled one),
    face_price metres dearer than its way (inf: only once no floor frontier is left), and with face_until only while
    its memory knows fewer than face_until plates (experiment 178; None: at any count), and with face_way only while
    its battery spares that (0 to 1) over the walk to the viewpoint and on to the nearest plate its memory knows,
    lit or dark (fast_reflex.step; experiment 180; None: at any battery). glance: with reach, while its memory
    knows fewer than glance plates, awake, it turns on the spot to the side of a wall its camera has not faced that
    the least turn faces, the digest teacher turning only (fast_reflex.glance; experiment 190; None: never), once it
    has walked glance_every metres or more since its last sweep of glances ended (0: whenever one is left; only the
    compiled one). pan: the degrees its camera turns off its heading, to the left and to the right in turn, looking
    ahead between (fast_reflex.FastReflex; forage2d.PAN_LIMIT; experiment 193; None: it looks ahead; only the
    compiled one). dark_hold: the seconds its memory holds a plate dark at its first miss (fast_reflex.FastReflex;
    experiment 152; None: the brain's own; only the compiled one). lasts: with the plates held dark sensed and the
    frontier, the battery to spare over the walk to a plate held dark and the wait there for its relight, without
    which, while a frontier is left, its senses do not show that plate and, teaching, the teacher explores once they
    show none (fast_reflex.step; experiment 152; None: they always do; only the compiled one). patience: (metres,
    plates): once its memory knows that many plates,
    after more than that many metres walked for the frontier since it last learnt a plate, its frontier senses go
    quiet, as when none is left, until it learns another (fast_reflex.step; experiment 153; None: never; only the
    compiled one). early: the seconds after which a plate its memory holds dark may have relit: its battery lasting
    the walk to and the wait at none held dark, its senses show the nearest held dark that long or longer, hungry or
    not (fast_reflex.step; experiment 164; None: never; only the compiled one). last: lying on a plate its memory
    holds dark whose relight it expects after the battery runs out, once the battery only just lasts the walk to the
    plate held dark expected to relight soonest (less than this to spare), its senses show that plate: the teacher's
    last walk (fast_reflex.step; experiment 199; None: never; only the compiled one), last_relight s after its memory
    found each plate dark taken as its relight, rather than the memory's wait (experiment 203; None: the memory's).
    know_relight: an oracle, its memory holds each plate it knows that is truly dark till its true relight
    (fast_reflex.step; experiment 206; only the compiled one). dark_lying: its memory finds a plate dark by its tag
    unseen there only lying on it (fast_reflex.step; experiment 250; only the compiled one). map_forget: the time
    constant (s) with which its map fades toward unknown (FastReflex; experiment 251; only the compiled one).
    fallback: with free, once no frontier
    can be reached over the floor its map holds free, the frontier is the one reached over the cells it does not hold
    free too (fast_reflex.reach; experiment 166; only the compiled one). lit_explore: with the frontier sensed, the
    battery to spare (at least 0) over the walk to the frontier as the crow flies, with which, while a frontier is
    left, its senses do not show the plates held lit: fed, the teacher explores on what it can spare and goes back to
    eat as its battery runs down (fast_reflex.step; experiment 167; None: they always do; only the compiled one).
    border: with reach, a block's cells not looked at beside a block looked at less than UNLOOKED of are frontier too
    (fast_reflex.reach; issue 58; only the compiled one). renew: with reach, (seconds, battery): with no frontier left
    to reach while its memory knows fewer plates than its flat has (as its owner would tell it) and its battery at
    least battery, it forgets the floor it has looked at and looks at it all again, at most once every seconds; the
    frontier it then has goes quiet below battery and once every plate is known (fast_reflex.step; experiment 171;
    None: never; only the compiled one). reopen: with renew, it forgets only how much of each block it has looked at,
    not the floor (fast_reflex.step; experiment 171). renew_way: with renew, the battery to spare over the walk to the
    renewed frontier and on to the plate held lit nearest it, as the crow flies, without which that frontier goes
    quiet, as it does with none held lit (fast_reflex.step; experiment 175; None: never)."""
    way = {"unknown": unknown, "turn": turn, "reach": reach, "free": free, "face": face, "face_price": face_price,
           "fallback": fallback, "border": border, "renew": renew, "reopen": reopen, "renew_way": renew_way,
           "face_until": face_until, "face_way": face_way, "look_near": look_near, "walk_gain": walk_gain,
           "glance": glance, "glance_every": glance_every, "pan": pan, "look_reach": look_reach}
    if margin is not None:
        way["margin"] = margin
    if teach and dark is not None and dark != explore:
        raise ValueError(f"the teacher's senses show dark plates below its explore battery ({explore}), not {dark}")
    if np.shape(params)[1] == RULES:
        from spider.fast_reflex import FastReflex
        return FastReflex(model, params, copies, life, hand=True, cone=cone, walls=walls, wall=wall,
                          dark_after=dark_after, emptied=emptied, clean=clean, keep_relight=keep_relight,
                          camera_margin=camera_margin, dark_hold=dark_hold, **way)
    if teach:
        from spider.fast_reflex import FastReflex
        return FastReflex(model, params, copies, life, hidden=hidden, occlude=occlude, tutor=True, cone=cone,
                          walls=walls, wall=wall, dark_after=dark_after, emptied=emptied, clean=clean, explore=explore,
                          until=until, fed=fed, fed_until=fed_until, wait=wait, dark_fed=dark_fed,
                          keep_relight=keep_relight, charged=charged, hold=hold, depth=depth, known=known,
                          through=through, camera_margin=camera_margin, stay=stay, relight=relight, afford=afford,
                          reserve=reserve, lit_afford=lit_afford, lit_price=lit_price, dark_idle=dark_idle,
                          dark_hold=dark_hold, lasts=lasts, patience=patience, early=early, lit_explore=lit_explore,
                          wait_far=wait_far, last=last, last_relight=last_relight, reserve_any=reserve_any,
                          know_relight=know_relight, lie_within=lie_within, dark_lying=dark_lying,
                          map_forget=map_forget, **way)
    if device == "cpu":
        try:
            from spider.fast_reflex import FastReflex
            return FastReflex(model, params, copies, life, hidden=hidden, occlude=occlude, cone=cone, walls=walls,
                              wall=wall, dark_after=dark_after, emptied=emptied, clean=clean, explore=dark,
                              dark_fed=dark_fed, keep_relight=keep_relight, charged=charged, depth=depth, known=known,
                              through=through, camera_margin=camera_margin, relight=relight, afford=afford,
                              reserve=reserve, lit_afford=lit_afford, lit_price=lit_price, dark_idle=dark_idle,
                              dark_hold=dark_hold, lasts=lasts, patience=patience, early=early,
                              lit_explore=lit_explore, last=last, last_relight=last_relight,
                              reserve_any=reserve_any, know_relight=know_relight, dark_lying=dark_lying,
                              map_forget=map_forget, **way)
        except ImportError:
            pass
    if dark is not None or dark_fed is not None or relight or afford or reserve is not None or \
            reserve_any is not None:
        raise NotImplementedError("the dark plates sensed when hungry (--dark-below, --dark-fed, --dark-relight, "
                                  "--dark-afford, --dark-reserve, --dark-reserve-any) are only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if dark_hold is not None or lasts is not None or early is not None or last is not None or \
            last_relight is not None or know_relight or dark_lying or map_forget is not None:
        raise NotImplementedError("the memory's first hold of a plate dark (--dark-hold), the plates held dark "
                                  "whose wait the battery does not last hidden (--dark-lasts), those that may "
                                  "have relit shown (--dark-early), the last walk (--dark-last) and the true "
                                  "relights known (--know-relight) and the plates found dark only lying "
                                  "(--dark-lying) are only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if patience is not None:
        raise NotImplementedError("the explorer's patience (--explore-patience) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if lit_explore is not None:
        raise NotImplementedError("the plates held lit hidden while the battery reaches a frontier with some to spare "
                                  "(--lit-explore) are only the compiled reflex's (spider/fast_reflex.py)")
    if lit_afford is not None or lit_price is not None:
        raise NotImplementedError("the plates held lit hidden when the battery lasts no walk to them (--lit-afford) "
                                  "are only the compiled reflex's (spider/fast_reflex.py)")
    if dark_idle:
        raise NotImplementedError("the plates held dark shown once no frontier is left (--dark-idle) are only the "
                                  "compiled reflex's (spider/fast_reflex.py)")
    if keep_relight:
        raise NotImplementedError("the relight kept when a plate is found dark again (--keep-relight) is only the "
                                  "compiled reflex's (spider/fast_reflex.py)")
    if cone:
        raise NotImplementedError("the sonar's cone (--sonar-cone) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if walls:
        raise NotImplementedError("the walls known from the start (--know-walls) are only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if wall:
        raise NotImplementedError("the way's wall cost (--wall-cost) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if dark_after > 1:
        raise NotImplementedError("a plate held dark after more than one miss (--dark-after) is only the compiled "
                                  "reflex's (spider/fast_reflex.py)")
    if emptied:
        raise NotImplementedError("a plate held dark once its charge stops (--dark-when-emptied) is only the compiled "
                                  "reflex's (spider/fast_reflex.py)")
    if clean:
        raise NotImplementedError("the map cleaned of its false walls (--clean-map) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if margin is not None:
        raise NotImplementedError("the way's margin (--way-margin) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if unknown != 1:
        raise NotImplementedError("the way's unknown cost (--unknown-cost) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if turn:
        raise NotImplementedError("the frontier's turn cost (--frontier-turn) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if reach or free or face or fallback or border or renew is not None or renew_way is not None \
            or face_until is not None or face_way is not None or glance is not None:
        raise NotImplementedError("the frontier along the way (--frontier-reach, --frontier-free, --frontier-face, "
                                  "--face-until, --face-way, --frontier-fallback, --frontier-border, "
                                  "--frontier-renew, --frontier-renew-way, --glance) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if pan is not None:
        raise NotImplementedError("the camera's pan (--pan) is only the compiled reflex's (spider/fast_reflex.py)")
    if charged:
        raise NotImplementedError("the charge since lying down (--sense-charged) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if depth or known or through:
        raise NotImplementedError("the look's depth past a wall (--occlude-depth, --occlude-known, --occlude-wall) "
                                  "is only the compiled reflex's (spider/fast_reflex.py)")
    if camera_margin:
        raise NotImplementedError("the camera's margin (--camera-margin) is only the compiled reflex's "
                                  "(spider/fast_reflex.py)")
    if walk_gain is not None:
        raise NotImplementedError("the walks priced at the robot's own pace (--walk-gain) are only the compiled "
                                  "reflex's (spider/fast_reflex.py)")
    if look_near:
        raise NotImplementedError("the look stopped at the camera's near limit (--look-near) is only the compiled "
                                  "reflex's (spider/fast_reflex.py)")
    if look_reach is not None:
        raise NotImplementedError("the look kept within the tags' reach the brain takes (--look-reach) is only the "
                                  "compiled reflex's (spider/fast_reflex.py)")
    return Reflex(model, params, copies, life, device, hidden, occlude)


def make_planner(model, params, seeds, life, device="cpu", horizon=HORIZON, forget=False):
    """A planner for every brain (rows of params) in every seed's episode, in run's order."""
    params = np.atleast_2d(params)
    return Planner(model, np.repeat(params, len(seeds), axis=0), len(params), life, device, horizon, forget)


def make_oracle(model, params, args):
    """The teacher args.agent names (ORACLES) for every brain (rows of params)."""
    from spider import oracle
    if args.agent in ("oracle-legs", "oracle-legs-seen"):
        return oracle.LegsOracle(len(np.atleast_2d(params)), model=model, seen_only=args.agent == "oracle-legs-seen")
    explorer = args.agent.endswith(("-explorer", "-settled"))
    above = getattr(args, "explore_above", None)
    return oracle.Oracle(len(np.atleast_2d(params)), seen_only=args.agent.startswith("oracle-seen"),
                         sleep=bool(getattr(args, "sleep", False)), knows=ORACLES[args.agent],
                         explore_above=(oracle.EXPLORE_ABOVE if above is None else above) if explorer else None,
                         roam=not args.agent.endswith("-settled"), model=model,
                         harvest=getattr(args, "fitness", None) == "energy", camp=args.agent == "oracle-camp",
                         cone=bool(getattr(args, "sonar_cone", False)))


class Aiming:
    """A compiled reflex (spider/fast_reflex.py) that also appends to aims after each decision, for the robots keep
    picks (None: all), its aim (fast_reflex.step's: x, y, kind), what its memory then held of each tag's plate,
    TAG_LIMIT of each: the seconds till the relight it expects (0 once due, held lit; NaN: not known), then the
    plate's x and y, and last the gains it has learnt on the model's move (forward, left, turn), by which --walk-gain
    prices its walks. With maps (seconds, a list), at the decision nearest each of those seconds it also appends to
    the list that time and copies of what its memory held: the map (grid), the cells looked at and the walls' sides
    faced (fast_reflex's faced; none without --frontier-face or --glance), each for the robots keep picks."""

    def __init__(self, inner, aims, keep=None, maps=None):
        self.inner, self.aims, self.copies = inner, aims, inner.copies
        self.keep = slice(None) if keep is None else keep
        self.maps = maps

    def __call__(self, o):
        command = self.inner(o)
        r, inner, t = self.keep, self.inner, float(o["time"])
        wait = np.where(inner.known[r], np.maximum(inner.until[r] - t, 0.0), np.nan)
        gains = inner.gain_sums[r, 0] / inner.gain_sums[r, 1]
        self.aims.append(np.concatenate([inner.aim[r], wait, inner.food[r, :, 0], inner.food[r, :, 1], gains], axis=1))
        if self.maps is not None and np.any(np.abs(np.asarray(self.maps[0], float) - t) <= forage2d.DECIDE / 2):
            self.maps[1].append((t, inner.grid[r].copy(), inner.looked[r].copy(), inner.faced[r].copy()))
        return command


def run(model, params, seeds, args, record=False, robust=False, device="cpu", hints=False, stats=None, share=0.5,
        standoff=None, dock=None, body=None, agent=None, sight=False, keep=None, aims=None, maps=None, journal=None):
    """The episodes of the brains (rows of params): planners, or with args.agent "reflex" the reflex with memory, or
    agent (one made by the caller, e.g. spider.distil's recorder; params are then unused);
    with hints, evolution's hints (args.meal, args.near, args.explore) count in the fitness; stats, share and body: see
    forage2d.run; keep: forage2d.run's; standoff: forage2d.run's, if not args.standoff; dock: forage2d.run's (pad, still, charge), if not
    args' (--pad, --rest, --charge); aims, a list: takes the reflex's aim (fast_reflex.step's) after each decision;
    maps (seconds, a list), with aims: takes its memory's maps at those seconds (Aiming's); journal: forage2d.run's."""
    kind = getattr(args, "agent", "planner")
    if agent is None and getattr(args, "know_walls", False) and kind not in ("reflex", "hand"):
        raise NotImplementedError("the walls known from the start (--know-walls) are only the reflex's")
    if agent is None and getattr(args, "wall_cost", 0) and kind not in ("reflex", "hand"):
        raise NotImplementedError("the way's wall cost (--wall-cost) is only the reflex's")
    if agent is None and (getattr(args, "dark_after", 1) or 1) > 1 and kind not in ("reflex", "hand"):
        raise NotImplementedError("a plate held dark after more than one miss (--dark-after) is only the reflex's")
    if agent is None and getattr(args, "dark_when_emptied", False) and kind not in ("reflex", "hand"):
        raise NotImplementedError("a plate held dark once its charge stops (--dark-when-emptied) is only the reflex's")
    if agent is None and getattr(args, "keep_relight", False) and kind not in ("reflex", "hand"):
        raise NotImplementedError("the relight kept when a plate is found dark again (--keep-relight) is only the "
                                  "reflex's")
    if agent is None and getattr(args, "clean_map", False) and kind not in ("reflex", "hand"):
        raise NotImplementedError("the map cleaned of its false walls (--clean-map) is only the reflex's")
    if agent is None and getattr(args, "way_margin", None) is not None and kind not in ("reflex", "hand"):
        raise NotImplementedError("the way's margin (--way-margin) is only the reflex's")
    if agent is None and (getattr(args, "unknown_cost", 1) or 1) != 1 and kind not in ("reflex", "hand"):
        raise NotImplementedError("the way's unknown cost (--unknown-cost) is only the reflex's")
    if agent is None and (getattr(args, "frontier_reach", False) or getattr(args, "frontier_free", False)
                          or getattr(args, "frontier_face", False) or getattr(args, "frontier_fallback", False)
                          or getattr(args, "frontier_border", False)
                          or getattr(args, "frontier_renew", None) is not None) \
            and kind not in ("reflex", "hand"):
        raise NotImplementedError("the frontier along the way (--frontier-reach) is only the reflex's")
    if agent is not None:
        planner = agent
    elif getattr(args, "agent", "planner") in ORACLES:
        planner = make_oracle(model, params, args)
    elif getattr(args, "agent", "planner") in ("reflex", "hand"):
        params = np.atleast_2d(params)
        planner = reflex_of(model, np.repeat(params, len(seeds), axis=0), len(params), args, device,
                            bool(getattr(args, "teach", False)))
    else:
        planner = make_planner(model, params, seeds, args.life, device, getattr(args, "horizon", HORIZON),
                               getattr(args, "forget", False))
    if aims is not None and hasattr(planner, "aim"):
        planner = Aiming(planner, aims, keep, maps)
    return forage2d.run(None, 0, seeds, record=record, keep=keep, robust=robust, regrow=args.regrow, margin=args.margin,
                        foods=args.foods, heat=getattr(args, "heat", None) or "guess", life=args.life, seconds=args.seconds, agent=planner,
                        meal=hints * getattr(args, "meal", 0.0), near=hints * getattr(args, "near", 0.0),
                        explore=hints * getattr(args, "explore", 0.0), changing=getattr(args, "changing", False),
                        gap=getattr(args, "gap", None) or forage2d.BARRIER_GAP,
                        collision=prices(args)[0], hit=prices(args)[1], stats=stats, share=share,
                        standoff=(getattr(args, "standoff", None) or 0.0) if standoff is None else standoff,
                        camera_lag=getattr(args, "camera_lag", None) or 0.0,
                        dock_out=getattr(args, "dock_out", None) or forage2d.DOCK,
                        plate_clear=getattr(args, "plate_clear", None) or 0.0,
                        sleep=bool(getattr(args, "sleep", False)),
                        delay=forage2d.SIT if getattr(args, "delay", None) is None else args.delay,
                        reliability=1.0 if getattr(args, "reliability", None) is None else args.reliability,
                        real=bool(getattr(args, "real", False)), reserve=getattr(args, "reserve", None),
                        refill=tuple(getattr(args, "refill", None) or REFILL), body=body,
                        apart=bool(getattr(args, "apart", False)),
                        camera_walls=bool(getattr(args, "camera_walls", False))
                        or str(getattr(args, "agent", None)).startswith("oracle-camera"),
                        camera_near=bool(getattr(args, "camera_near", False)), sight=sight,
                        camera_measured=bool(getattr(args, "camera_measured", False)),
                        energy=getattr(args, "fitness", None) == "energy",
                        known=getattr(args, "know_chargers", None) or 0.0,
                        area=getattr(args, "charger_area", None),
                        touch_awake=bool(getattr(args, "touch_awake", False)),
                        start_charge=tuple(getattr(args, "start_charge", None) or (0.6, 1.0)),
                        net_charge=bool(getattr(args, "net_charge", False)), journal=journal,
                        **dict(zip(("pad", "still", "charge"), dock or docking(args, 1.0))))


def prices(args):
    """The prices of a second touching and of a blow (--collision, --hit) or, not given, forage2d.run's: with
    --fitness energy the judge's (forage2d.TOUCH times the walking drain, forage2d.BLOW batteries)."""
    energy = getattr(args, "fitness", None) == "energy"
    collision, hit = getattr(args, "collision", None), getattr(args, "hit", None)
    return (collision if collision is not None else forage2d.TOUCH if energy else forage2d.COLLISION,
            hit if hit is not None else forage2d.BLOW if energy else 0.0)


# How long a depleting charger takes to refill from empty (s, from and to; --refill, forage2d.run's refill).
REFILL = (600.0, 1200.0)

# The dock's settings that start from the old food (a generous plate, any move, filling at once) when ramped.
DOCK_START = (0.5, 1.0, forage2d.EAT)


def docking(args, progress):
    """The dock (forage2d.run's pad, still, charge) progress (0 to 1) of the way from DOCK_START to args'; no
    --pad: the old food."""
    if getattr(args, "pad", None) is None:
        return None, 1.0, forage2d.EAT
    target = (args.pad, args.rest, args.charge)
    return tuple(a + progress * (b - a) for a, b in zip(DOCK_START, target))


def evolve(args):
    import cma

    out = Path(args.run)
    state_file = out / "es.pkl"
    provenance.record(out)
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        saved = json.loads((out / "args.json").read_text())
        for key in ("model", "life", "foods", "regrow", "margin", "robust", "seconds", "episodes", "population"):
            setattr(args, key, saved[key])
        for key, default in (("agent", "planner"), ("meal", 0.0), ("near", 0.0), ("explore", 0.0), ("changing", False),
                             ("gap", None), ("collision", None), ("budget", None), ("price_step", PRICE_STEP),
                             ("price_control", False),
                             ("hidden", None), ("ramp", None), ("standoff", None), ("standoff_ramp", None),
                             ("pad", None), ("rest", 1.0), ("charge", forage2d.EAT), ("start_charge", None), ("dock_ramp", None),
                             ("camera_lag", None), ("dock_out", None), ("plate_clear", None),
                             ("collision_ramp", None), ("collision_from", 0.1),
                             ("dock_out_ramp", None), ("dock_out_from", 0.8), ("near_plate", False),
                             ("sleep", False), ("plates_known", False), ("delay", None), ("reliability", None), ("pad_ramp", None),
                             ("pad_from", 6.0), ("heat", "guess"), ("real", False), ("reserve", None),
                             ("refill", None), ("apart", False), ("camera_walls", False), ("camera_near", False),
                             ("occlude", False), ("fitness", "awake"), ("know_chargers", 0.0), ("know_ramp", None),
                             ("sonar_cone", False), ("know_walls", False), ("wall_cost", 0), ("dark_after", 1),
                             ("dark_when_emptied", False), ("clean_map", False), ("way_margin", None),
                             ("unknown_cost", 1), ("frontier_turn", 0.0), ("dark_below", None),
                             ("dark_fed", None), ("keep_relight", False), ("frontier_reach", False),
                             ("sense_charged", False), ("camera_measured", False), ("charger_area", None),
                             ("touch_awake", False), ("net_charge", False), ("frontier_free", False),
                             ("occlude_depth", 0.0),
                             ("occlude_known", False), ("occlude_wall", 0.0), ("camera_margin", 0.0),
                             ("dark_relight", 0.0), ("dark_afford", False), ("dark_reserve", None),
                             ("lit_afford", None), ("dark_idle", False), ("frontier_face", False),
                             ("face_price", 0.0), ("dark_hold", None), ("dark_lasts", None),
                             ("explore_patience", None), ("dark_early", None), ("frontier_fallback", False),
                             ("lit_explore", None), ("frontier_border", False), ("frontier_renew", None),
                             ("frontier_reopen", False), ("lit_afford_price", None), ("frontier_renew_way", None),
                             ("face_until", None), ("face_way", None), ("look_near", False),
                             ("walk_gain", None), ("glance", None), ("glance_every", 0.0), ("pan", None),
                             ("look_reach", None), ("dark_last", None), ("dark_last_relight", None),
                             ("dark_reserve_any", None), ("know_relight", False),
                             ("dark_lying", False), ("map_forget", None)):
            setattr(args, key, saved.get(key, default))
        if args.budget is not None:
            rows = (out / "price.csv").read_text().split()[1:]
            args.collision = float(rows[-1].split(",")[1]) if rows else args.collision or 0.0
            if args.price_control:
                last = rows[-1].split(",") if rows else None
                control = ((float(last[3]), float(last[4])) if last else
                           (None, float(np.log(max(args.collision, PRICE_FLOOR)))))
        if (saved.get("flat"), saved.get("extent", 2.8)) != (os.environ.get("SPIDER_FLAT"), EXTENT):
            raise SystemExit(f"{out} was evolved with SPIDER_FLAT={saved.get('flat')} and a map of "
                             f"{saved.get('extent', 2.8)} m: set them as then")
        print(f"Resuming {out} at generation {es.countiter}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        args.flat, args.extent = os.environ.get("SPIDER_FLAT"), EXTENT
        init = settings(args.init, argparse.Namespace()) if args.init and args.agent == "reflex" else None
        # A reflex that senses the charge since lying down keeps the sense: its params' number does not say it has it.
        args.sense_charged = max(int(getattr(args, "sense_charged", False) or 0),
                                 int(init.sense_charged or 0) if init else 0)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        if args.budget is not None:
            args.collision = args.collision or 0.0
            (out / "price.csv").write_text("generation,collision,touching" +
                                           (",smoothed,integral" if args.price_control else "") + "\n")
            control = (None, float(np.log(max(args.collision, PRICE_FLOOR))))
        start = (np.load(args.init)["params"] if args.init else
                 np.zeros(reflex_size(hidden=args.hidden)) if args.agent == "reflex" else
                 np.zeros(RULES) if args.agent == "hand" else np.append(START.ravel(), 0.0))
        if args.agent == "reflex":
            start = grow(start, args.frontier, args.path, args.forgetting, args.hidden,
                         init.hidden if init else None,
                         near=bool(getattr(args, "near_plate", False)), sleep=bool(getattr(args, "sleep", False)),
                         known=bool(getattr(args, "plates_known", False)), charged=args.sense_charged,
                         has_charged=int(init.sense_charged or 0) if init else 0)
        es = cma.CMAEvolutionStrategy(start, args.sigma, {"popsize": args.population, "CMA_diagonal": True,
                                                          "seed": args.seed, "verbose": -9})
        best_test = -float("inf")
    model = Model(args.model, args.device)
    limit_threads(args.threads)
    while es.countiter < args.generations:
        generation, start = es.countiter, time.time()
        seeds = np.random.default_rng(args.seed * 1_000_003 + generation).integers(0, TRAIN_END, args.episodes).tolist()
        candidates = es.ask()
        stats = {}
        # With a ramp, the mixed world's roaming episodes come in gradually: none at first, half from args.ramp on.
        share = 0.5 * min(1.0, generation / args.ramp) if args.ramp else 0.5
        # The food moves out from the walls gradually too, if asked: from the wall to args.standoff (m).
        standoff = (args.standoff or 0.0) * (min(1.0, generation / args.standoff_ramp) if args.standoff_ramp else 1.0)
        dock = docking(args, min(1.0, generation / args.dock_ramp) if args.dock_ramp else 1.0)
        # Where it can charge narrowing gradually, if asked: geometrically from args.pad_from to --pad (m).
        if args.pad_ramp:
            dock = (args.pad_from * (args.pad / args.pad_from) ** min(1.0, generation / args.pad_ramp),) + dock[1:]
        # The price of touching rising gradually, if asked: geometrically from args.collision_from to args.collision.
        world = args
        if args.collision_ramp and args.budget is None:
            final = prices(args)[0]
            price = args.collision_from * (final / args.collision_from) ** min(1.0, generation / args.collision_ramp)
            world = argparse.Namespace(**{**vars(args), "collision": price})
        # The plate coming in from far off the wall gradually, if asked: linearly from args.dock_out_from to --dock-out.
        if args.dock_out_ramp:
            final = args.dock_out or forage2d.DOCK
            out_now = args.dock_out_from + (final - args.dock_out_from) * min(1.0, generation / args.dock_out_ramp)
            world = argparse.Namespace(**{**vars(world), "dock_out": out_now})
        # The chargers known from the start fading, if asked: linearly from args.know_chargers to none.
        if args.know_ramp:
            known = args.know_chargers * (1.0 - min(1.0, generation / args.know_ramp))
            world = argparse.Namespace(**{**vars(world), "know_chargers": known})
        fitness = run(model, np.array(candidates), seeds, world, robust=args.robust, device=args.device,
                      hints=True, stats=stats, share=share, standoff=standoff, dock=dock).mean(axis=1)
        es.tell(candidates, (-fitness).tolist())
        if args.budget is not None:
            # A budget, not a fixed price: the price of touching rises while the population touches more than the
            # budget (s per episode) and falls while it touches less (a Lagrange multiplier, updated every generation).
            touching = float(stats["contact_awake" if getattr(args, "touch_awake", False) else "contact"].mean())
            if args.price_control:
                control, args.collision = control_price(control, touching, args.budget)
                extra = f",{control[0]:.2f},{control[1]:.6f}"
            else:
                args.collision = max(0.0, args.collision + args.price_step * (touching - args.budget))
                extra = ""
            with open(out / "price.csv", "a") as f:
                f.write(f"{generation},{args.collision:.6f},{touching:.2f}{extra}\n")
        test = ""
        if generation % 10 == 0 or es.countiter == args.generations:
            # With a budget the price moves, so the champion is chosen at the usual price.
            judged = argparse.Namespace(**{**vars(args), "collision": None}) if args.budget is not None else args
            if args.know_ramp:
                judged = argparse.Namespace(**{**vars(judged), "know_chargers": 0.0})
            value = float(run(model, np.asarray(es.mean), TEST_SEEDS, judged, robust=args.robust,
                              device=args.device).mean())
            test = f"{value:.4f}"
            if value > best_test:
                best_test = value
                np.savez(out / "champion.npz", params=np.asarray(es.mean), generation=generation, test=value)
        seconds = time.time() - start
        with open(out / "fitness.csv", "a") as f:
            f.write(f"{generation},{fitness.max():.4f},{fitness.mean():.4f},{test},{es.sigma:.4f},{seconds:.2f}\n")
        print(f"gen {generation}: best {fitness.max():.2f} mean {fitness.mean():.2f} {('test ' + test) if test else ''}"
              f" ({seconds:.1f} s)", flush=True)
        with open(state_file.with_suffix(".tmp"), "wb") as f:
            pickle.dump((es, best_test), f)
        state_file.with_suffix(".tmp").replace(state_file)
    print(f"Best test {best_test:.4f}, champion in {out}/champion.npz")


def settings(brain, args):
    """The world a brain was evolved in (its run's args.json), unless given, and a reflex's hidden units (None if its
    run predates --hidden: layout reads them from the params' number). A brain's npz carries no "hidden": that marks
    forage2d's brains (see spider/forage.py)."""
    saved_path = Path(brain).parent / "args.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else {}
    if brain.endswith(".npz"):
        with np.load(brain) as z:
            # A brain saved to gaits/ carries its world with it.
            if "world" in z:
                saved = json.loads(str(z["world"]))
            elif not saved:
                # Else it would run in the defaults' world, unlike the one it was evolved in.
                raise FileNotFoundError(f"{brain} carries no world and has no args.json beside it: copy its run's "
                                        f"args.json with it")
    for key, default in (("agent", "planner"), ("model", None), ("life", 300.0), ("foods", 4), ("regrow", 30.0),
                         ("margin", 0.06), ("seconds", forage2d.HEAT_SECONDS), ("changing", False), ("gap", None),
                         ("hidden", None), ("ramp", None), ("standoff", 0.0),
                         ("pad", None), ("rest", 1.0), ("charge", forage2d.EAT), ("start_charge", None), ("dock_out", None),
                         ("plate_clear", None), ("hit", None), ("sleep", False), ("delay", None),
                         ("reliability", None), ("heat", "guess"), ("real", False), ("reserve", None),
                         ("refill", None), ("apart", False), ("camera_walls", False), ("camera_near", False),
                         ("occlude", False), ("fitness", "awake"), ("know_chargers", 0.0), ("sonar_cone", False),
                         ("know_walls", False), ("wall_cost", 0), ("dark_after", 1),
                         ("dark_when_emptied", False), ("clean_map", False), ("way_margin", None),
                         ("unknown_cost", 1), ("frontier_turn", 0.0), ("dark_below", None),
                         ("dark_fed", None), ("keep_relight", False), ("frontier_reach", False),
                         ("sense_charged", False), ("camera_measured", False), ("charger_area", None),
                         ("touch_awake", False), ("net_charge", False), ("frontier_free", False),
                         ("occlude_depth", 0.0),
                         ("occlude_known", False), ("occlude_wall", 0.0), ("camera_margin", 0.0),
                         ("dark_relight", 0.0), ("dark_afford", False), ("dark_reserve", None),
                         ("lit_afford", None), ("dark_idle", False), ("frontier_face", False), ("face_price", 0.0),
                         ("dark_hold", None), ("dark_lasts", None), ("explore_patience", None), ("dark_early", None),
                         ("frontier_fallback", False), ("lit_explore", None), ("frontier_border", False),
                         ("frontier_renew", None), ("frontier_reopen", False), ("lit_afford_price", None),
                         ("frontier_renew_way", None), ("face_until", None), ("face_way", None),
                         ("look_near", False), ("walk_gain", None), ("glance", None), ("glance_every", None),
                         ("pan", None), ("look_reach", None), ("dark_last", None), ("dark_last_relight", None),
                         ("dark_reserve_any", None), ("know_relight", False),
                             ("dark_lying", False), ("map_forget", None)):
        if getattr(args, key, None) is None:
            setattr(args, key, saved.get(key, default))
    if saved and saved.get("extent", 2.8) != EXTENT:
        print(f"note: {brain} was evolved with a map of {saved.get('extent', 2.8)} m, it runs with {EXTENT} m "
              f"(SPIDER_EXTENT, SPIDER_FLAT)", file=sys.stderr)
    # Judged at the price it was trained at (Lessons: one metric); a budget's price moved, so the usual one then.
    if getattr(args, "collision", None) is None and saved.get("budget") is None:
        args.collision = saved.get("collision")
    return args


def brain_params(args):
    """A saved brain's params; 'start': the planner's hand-set weights; 'hand': the baseline's untuned rules;
    'oracle': the teacher that knows the world (spider/oracle.py); 'oracle-seen': it goes only to tags it has seen;
    'oracle-camera', 'oracle-sonar': it also knows only the walls and posts it has felt (experiment 78); with
    '-explorer' after these three, it explores also while it has charge to spare (--explore-above, issue 40); with
    '-settled', the explorer's control: all the explorer's habits but that one (spider/oracle.py, EXPLORE_ABOVE);
    'oracle-sonar-map': oracle-sonar whose walls and posts are the reflex brain's own map (experiment 87);
    'oracle-camp': the oracle that lies down on the first plate it gets to and never gets up (issue 45's baseline);
    'oracle-legs': the harvesting oracle with its way and speed kept for six legs (oracle.LegsOracle, exp466);
    'oracle-legs-seen': the same, going only to the mats it has seen (the second oracle: the map and pose known)."""
    if args.brain in ORACLES:
        args.agent = args.brain
        return np.zeros(1)
    if args.brain == "hand":
        args.agent = "hand"
        return np.zeros(RULES)
    return np.load(args.brain)["params"] if args.brain.endswith(".npz") else np.append(START.ravel(), 0.0)


# The classical teachers (spider/oracle.py) by name, and what each knows of the walls and posts (Oracle's knows).
ORACLES = {"oracle": "all", "oracle-seen": "all", "oracle-camera": "camera", "oracle-sonar": "sonar",
           "oracle-seen-explorer": "all", "oracle-camera-explorer": "camera", "oracle-sonar-explorer": "sonar",
           "oracle-seen-settled": "all", "oracle-camera-settled": "camera", "oracle-sonar-settled": "sonar",
           "oracle-sonar-map": "map", "oracle-camp": "all", "oracle-legs": "all",
           "oracle-legs-seen": "all"}
# score's arenas: apart from TEST_SEEDS (evolution draws its training seeds below spider.seeds.TRAIN_END, never these).
EPISODE_BASE = 2_000_000
# Arenas run (and recorded) at once by score.
SCORE_BATCH = 128


def score_batch(seed, episodes, first=0):
    """The arenas score runs in one batch with seed (score's --episodes from --first, SCORE_BATCH a batch) and seed's
    index among them: the episodes' noise comes from one generator a batch, so an arena run alone is another episode.
    Without episodes, seed alone."""
    if not episodes:
        return [seed], 0
    seeds = list(range(EPISODE_BASE + first, EPISODE_BASE + first + episodes))
    if seed not in seeds:
        raise ValueError(f"arena {seed} is not among score's {episodes} from {EPISODE_BASE + first}")
    k = seeds.index(seed)
    start = k - k % SCORE_BATCH
    return seeds[start:start + SCORE_BATCH], k - start


def limit_threads(threads):
    """At most that many threads for torch and numba (else each takes every core: several runs on one machine choke)."""
    torch.set_num_threads(threads)
    try:
        import numba
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    except ImportError:
        pass


def score(args):
    if args.threads:
        limit_threads(args.threads)
    args = settings(args.brain, args)
    model = Model(args.model, args.device)
    params = brain_params(args)
    # Evolution's 16 test seeds give a standard error of about 20 (experiment 44): by default many more arenas.
    first = EPISODE_BASE + args.first
    seeds = list(range(first, first + args.episodes)) if args.episodes else TEST_SEEDS
    collision, hit = prices(args)
    energy = args.fitness == "energy"
    touching = "a second touching up and awake" if getattr(args, "touch_awake", False) else "a second touching"
    if energy:
        print(f"score: net energy (batteries) - {collision * forage2d.walking_drain(args.life):.6g} {touching} "
              f"({collision:g} times walking at full speed) - {hit:g} a blow")
    else:
        print(f"score: lived min - {collision:g} {touching} - {hit:g} a blow")
    for robust in (False, True):
        # In batches of arenas: a whole recorded track of 1024 arenas took 12 GB (900 s) to 27 GB (1800 s), and
        # several scores at once ran the Mac out of memory (a watchdog panic, 2026-12-12). The episodes' noise comes from
        # one generator per batch (forage2d.run), so scores since then differ from earlier ones within their error.
        parts = []
        for start in range(0, len(seeds), SCORE_BATCH):
            stats = {}
            fitness, track = run(model, params, seeds[start:start + SCORE_BATCH], args, record="light", robust=robust,
                                 device=args.device, stats=stats, sight=True)
            alive = track["battery"] > 0
            parts.append({"fitness": fitness, "lived": alive.sum(axis=1) * forage2d.DT,
                          "touched": track["touched"].sum(axis=1) * forage2d.DT,
                          "hot": (track["overheated"] & alive).sum(axis=1) * forage2d.DT,
                          "meals": track["ate"].sum(axis=1), "chargers": forage2d.chargers_eaten(track),
                          "hottest": track["temperature"].max(axis=1),
                          "battery": track["battery"][:, 0], **stats})
            del track
        got = {key: np.concatenate([np.ravel(part[key]) for part in parts]) for key in parts[0]}
        if args.each:
            world = "robust" if robust else "nominal"
            columns = columns if robust else [key for key in got if got[key].size == len(seeds)]
            with open(args.each, "a" if robust else "w") as f:
                if not robust:
                    f.write("\t".join(["world", "seed", *columns]) + "\n")
                f.writelines("\t".join([world, str(seed), *(f"{got[key][i]:.6g}" for key in columns)]) + "\n"
                             for i, seed in enumerate(seeds))
        fitness, lived = got["fitness"], got["lived"]
        error = fitness.std() / np.sqrt(fitness.size)
        print(f"{'robust' if robust else 'nominal':8} test {fitness.mean():.3f} ± {error:.3f}: lived {lived.mean():.0f} s of "
              f"{args.seconds:.0f} (the whole time in {np.mean(lived >= args.seconds - 1) * 100:.0f} % of episodes), "
              f"{got['meals'].mean():.1f} meals at {got['chargers'].mean():.1f} chargers, touched {got['touched'].mean():.2f} s ({got['blows'].mean():.1f} blows), overheated {got['hot'].mean():.0f}"
              f" s, hottest {got['hottest'].mean():.0f} °C" +
              (f"; awake {got['awake'].mean():.0f} s, asleep {got['asleep'].mean():.0f} s in "
               f"{got['sleeps'].mean():.1f} sleeps" if "awake" in got else "") +
              (f"; chargers went dark {got['darks'].mean():.1f} times" if "darks" in got else "") +
              (f", their refill lost while full {got['wasted'].mean():.3f} ({got['wasted_before'].mean():.3f} before "
               f"it first charged there), {got['left'].mean():.3f} left in them at the end" if "wasted" in got else "") +
              (f"; looked at {got['seen'].mean() * 100:.0f} % of the floor, {got['fresh'].mean() * 100:.0f} % within "
               f"{forage2d.FRESH / 60:.0f} min" if "seen" in got else "") +
              (f"; energy: took {got['taken'].mean():.3f} from chargers, spent {got['spent'].mean():.3f}, "
               f"{got['offspring'].mean():.3f} to offspring, battery {got['start'].mean():.3f} to "
               f"{got['end'].mean():.3f}" if energy else ""), flush=True)
    if energy:
        # The do-nothing baselines (issue 45): standing awake till the battery is empty, its gait's drift ignored,
        # or lying down at once anywhere (the dark room), losing what lying drains (forage2d.LYING_DRAIN).
        start = got["start"]
        lie = np.minimum(start, forage2d.LYING_DRAIN * args.seconds / args.life)
        print(f"{'still':8} test {-start.mean():.3f} ± {start.std() / np.sqrt(start.size):.3f}: stands awake till its "
              f"battery is empty, 0 meals", flush=True)
        print(f"{'lie':8} test {-lie.mean():.3f} ± {lie.std() / np.sqrt(lie.size):.3f}: lies down at once anywhere, "
              f"{np.mean(lie >= start) * 100:.0f} % of them dying, 0 meals", flush=True)
        return
    # The do-nothing baseline: a robot that treads in place drains its starting battery at that rate and eats nothing
    # (its gait's drift, which would carry it into a wall, ignored), so any behaviour has to beat this to pay at all.
    still = np.minimum(got["battery"] * args.life, args.seconds)
    print(f"{'still':8} test {np.mean(still / 60):.3f} ± {np.std(still / 60) / np.sqrt(still.size):.3f}: lived {still.mean():.0f} s standing, 0 meals", flush=True)


def show(args):
    if args.threads:
        limit_threads(args.threads)
    args = settings(args.brain, args)
    model = Model(args.model, args.device)
    params = brain_params(args)
    fitness, track = run(model, params, args.seeds, args, record=True, robust=args.robust, device=args.device)
    forage2d.draw(track, args.seeds, args.foods, args.svg)
    print(f"fitness {fitness.mean():.3f}: {np.round(fitness, 2).tolist()}")


def write_trace(track, path, aims=None):
    """The filmed robot decision by decision as a CSV: the time (s), its place, heading and battery, what has gone to
    its offspring (batteries; with --fitness energy), whether it lies down and whether it charges (also with a full
    battery; a meal is the start of a charge), the seconds it touched and its blows (as score counts them, film2d.blows)
    since the last decision, every plate's state (1 dark, 0 lit) in plate order and, with --reserve, what each plate
    holds (stock0, stock1, ...; batteries). With aims (decisions x 3 + 3 TAG_LIMIT + 3, Aiming's; the compiled
    reflex's), also what its way went for at that decision (aim: plate, dark, frontier or none: fast_reflex.AIM_*) and
    where (aim_x, aim_y; empty for none): the way input's target, which the digest teacher follows (issue 55); and what
    its memory held then (memory_cells): each tag's plate (held: L held lit, D held dark, . not known; a tag's plate is
    the plate of that number, the last tag's the rest), the straight way to the nearest plate held lit (lit_near, m;
    empty: none) and the seconds till the relight it expects at the nearest plate it knows (relight; 0: held lit; empty:
    none known), where it lies when it waits. Then the brain's command that drove it since the last decision (turn,
    forward, side: -1 to 1 of full speed, before the world's gains; 0 while it lies, gets up or overheats): a pupil that
    stands still where its teacher would walk shows there (experiment 154). Last, with aims, the gains it had learnt on
    the model's move (gain_forward, gain_left, gain_turn; 1 before it has learnt any), by which --walk-gain prices its
    walks (experiment 186; about the square roots of the body's own: issue 59). With a camera turned (--pan), last
    the camera's turn off the heading as it last looked (pan, radians; experiment 193)."""
    from spider import film2d
    every = round(DECIDE / forage2d.DT)
    skip = round(float(track.get("from", 0.0)) / forage2d.DT)  # SPIDER_RECORD_FROM: aims are kept from the start
    if aims is not None:
        aims = aims[skip // every:]
    battery, asleep, ate = track["battery"], track["asleep"], track["ate"]
    dark = np.isinf(track["gone"])
    stock = track.get("stock")
    hit = np.zeros(len(battery), int)
    hit[film2d.blows(track)] = 1
    with open(path, "w") as out:
        out.write("t,x,y,heading,battery,offspring,asleep,charging,meals,touched,blows,dark" +
                  ("".join(f",stock{i}" for i in range(stock.shape[1])) if stock is not None else "") +
                  (",aim,aim_x,aim_y,held,lit_near,relight" if aims is not None else "") + ",turn,forward,side" +
                  (",gain_forward,gain_left,gain_turn" if aims is not None else "") +
                  (",pan" if "pan" in track else "") + "\n")
        for j, k in enumerate(range(every - 1, len(battery), every)):
            if battery[k] <= 0:
                break
            span = slice(k + 1 - every, k + 1)
            out.write(f"{(skip + k + 1) * forage2d.DT:.1f},{track['pos'][k][0]:.3f},{track['pos'][k][1]:.3f},"
                      f"{track['heading'][k]:.3f},{battery[k]:.4f},{track['offspring'][k]:.4f},{int(asleep[k])},"
                      f"{int(track['charging'][k])},{int(ate[span].sum())},"
                      f"{track['touched'][span].sum() * forage2d.DT:.1f},{hit[span].sum()},"
                      f"{''.join('1' if d else '0' for d in dark[k])}" +
                      ("".join(f",{v:.4f}" for v in stock[k]) if stock is not None else "") +
                      (aim_cells(aims[j]) + memory_cells(aims[j], track["pos"][k]) if aims is not None else "") +
                      "".join(f",{v:.3f}" for v in track["command"][k][:3]) +
                      ("".join(f",{v:.4f}" for v in aims[j][-3:]) if aims is not None else "") +
                      (f",{track['pan'][k]:.3f}" if "pan" in track else "") + "\n")


def aim_cells(aim):
    """One decision's aim (fast_reflex.step's: x, y, kind) as write_trace's aim, aim_x and aim_y cells."""
    from spider.fast_reflex import AIMS
    kind = AIMS[int(aim[2])]
    return f",{kind},," if kind == "none" else f",{kind},{aim[0]:.3f},{aim[1]:.3f}"


def memory_cells(aim, pos):
    """One decision's memory (Aiming's after the aim: each tag's wait, then its plate's x and y; the gains after) as
    write_trace's held, lit_near and relight cells, the robot at pos."""
    wait, x, y = np.reshape(aim[3:-3], (3, -1))
    known = ~np.isnan(wait)
    lit = known & (np.nan_to_num(wait, nan=1.0) == 0)
    held = "".join("L" if l else "D" if k else "." for k, l in zip(known, lit))
    way = np.hypot(x - pos[0], y - pos[1])
    lit_near = f"{way[lit].min():.2f}" if lit.any() else ""
    relight = f"{wait[known][np.argmin(way[known])]:.0f}" if known.any() else ""
    return f",{held},{lit_near},{relight}"


def film(args):
    """One arena (score's robust world unless --nominal) as a top-down GIF (spider.film2d), with the docks and blows;
    with score's --episodes (and --first), the arena as score ran it (score_batch). With --trace, also its decisions as
    a CSV (write_trace); gif "-": the trace alone."""
    if args.threads:
        limit_threads(args.threads)
    args = settings(args.brain, args)
    model = Model(args.model, args.device)
    params = brain_params(args)
    seeds, k = score_batch(args.seed, args.episodes, args.first)
    stats = {}
    aims = [] if args.trace else None
    if args.maps and not args.trace:
        raise ValueError("--maps needs --trace")
    maps = (args.map_at or [], []) if args.maps else None
    fitness, track = run(model, params, seeds, args, record=True, robust=not args.nominal, device=args.device,
                         stats=stats, sight=True, keep=slice(k, k + 1), aims=aims, maps=maps)
    track = {key: v[0] for key, v in track.items()}
    if args.trace:
        write_trace(track, args.trace, np.array(aims)[:, 0] if aims else None)
    if maps is not None:
        if not maps[1]:
            raise ValueError(f"no decision near --map-at {args.map_at} in its {len(track['battery'])} steps")
        cells = lambda i, kind: np.array([m[i][0] for m in maps[1]], kind).reshape(len(maps[1]), GRID, -1)
        np.savez_compressed(args.maps, t=np.array([m[0] for m in maps[1]]), grid=cells(1, np.float32),
                            looked=cells(2, np.float32), faced=cells(3, np.uint8), cell=CELL, extent=EXTENT)
    summary = (f"score {np.ravel(fitness)[k]:.6g}, "
               f"lived {track.get('from', 0) + (track['battery'] > 0).sum() * forage2d.DT:.0f} s, "
               f"{track['ate'].sum()} dockings, touching {track['touched'].sum() * forage2d.DT:.0f} s, "
               f"{np.ravel(stats['blows'])[k]:.0f} blows")
    if args.gif == "-":
        print(f"{args.trace}: {summary}")
        return
    half = forage2d.world([args.seed], args.foods)[0][0][0]
    title = args.title or f"{Path(args.brain).parent.name}, arena {args.seed}"
    from spider import film2d
    from spider.show import save_gif
    images = film2d.frames(track, half, title, args.every, pad=args.pad, dock_out=args.dock_out or forage2d.DOCK)
    save_gif(images, args.gif, args.fps)
    print(f"{args.gif}: {len(images)} frames, {summary}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--data", required=True)
    c.add_argument("--episodes", type=int, default=256)
    c.add_argument("--copies", type=int, default=1)
    c.add_argument("--seconds", type=float, default=900.0)
    c.add_argument("--foods", type=int, default=4)
    c.add_argument("--seed", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--seed", type=int, default=1)
    e = sub.add_parser("evolve")
    e.add_argument("--run", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--init", help="start from this brain's drive weights")
    e.add_argument("--agent", choices=("planner", "reflex", "hand"), default="planner",
                   help="reflex: the ablation with the planner's memory and no imagination; hand: the hand-written "
                        "baseline on the same memory, frontier and way (its RULES settings tuned)")
    e.add_argument("--meal", type=float, default=0.0, help="hint: fitness for every meal (as forage2d's)")
    e.add_argument("--near", type=float, default=0.0, help="hint: fitness for every minute seeing a tag near")
    e.add_argument("--explore", type=float, default=0.0,
                   help="hint: fitness for every square of the arena (forage2d.CELL wide) walked into: curiosity")
    e.add_argument("--changing", action="store_true",
                   help="each episode's world changes (forage2d.changes): food taken away, a barrier put up")
    e.add_argument("--harder", dest="changing", action="store_const", const="harder",
                   help="the changing world's harder version: the barrier's gap on either side, and food that moves")
    e.add_argument("--alone", dest="changing", action="store_const", const="alone",
                   help="every episode one tag by a barrier (experiment 4's world): can the brain learn to search?")
    e.add_argument("--roam", dest="changing", action="store_const", const="roam",
                   help="one tag at a time, moving to another wall every few minutes: does curiosity pay?")
    e.add_argument("--mixed", dest="changing", action="store_const", const="mixed",
                   help="half the episodes --roam, half --alone")
    e.add_argument("--ramp", type=int,
                   help="with --mixed, the share of --roam episodes grows from none to half over this many generations "
                        "(the test is always half): the world changes gradually")
    e.add_argument("--gap", type=float, help="the barriers' gap (m; default forage2d.BARRIER_GAP): a wider one is easier")
    e.add_argument("--standoff", type=float,
                   help="the food out in the room: every tag on a post this far (m) from its wall (the test's too)")
    e.add_argument("--standoff-ramp", type=int,
                   help="with --standoff, the tags move out from the walls gradually, over this many generations")
    e.add_argument("--pad", type=float,
                   help="the food a charging dock: a plate this wide (radius, m) in front of each tag, never running out")
    e.add_argument("--rest", type=float, default=1.0,
                   help="with --pad, it charges only moving less than this (of any command, 0 to 1): lying down")
    e.add_argument("--charge", type=float, default=forage2d.EAT, help="with --pad, seconds to fill from empty")
    e.add_argument("--start-charge", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="each life's battery at the start, drawn between these (default 0.6 1.0)")
    e.add_argument("--dock-out", type=float,
                   help=f"with --pad, the plate's centre this far (m) out from its tag (default {forage2d.DOCK})")
    e.add_argument("--dock-out-ramp", type=int,
                   help="with --pad, the plate comes in from --dock-out-from to --dock-out over this many generations "
                        "(the test is always at --dock-out): far off the wall, docking needs no touching")
    e.add_argument("--dock-out-from", type=float, default=0.8, help="with --dock-out-ramp, the plate's distance at first")
    e.add_argument("--camera-lag", type=float, help="the brain sees the camera's view of that many seconds ago")
    e.add_argument("--plate-clear", type=float, help="with --pad: no barrier post nearer than this (m) to a plate's centre")
    e.add_argument("--dock-ramp", type=int,
                   help="with --pad, the dock goes gradually from the old food (plate 0.5 m, any move, filling at "
                        "once) to --pad, --rest and --charge, over this many generations")
    e.add_argument("--budget", type=float,
                   help="seconds touching allowed per episode: the price of touching (starting at --collision, or 0) "
                        "then moves every generation to keep the population's mean touching near it")
    e.add_argument("--price-step", type=float, default=PRICE_STEP,
                   help="with --budget, how fast the price moves (per generation, per second over the budget)")
    e.add_argument("--price-control", action="store_true",
                   help="with --budget, the price set by a controller on the smoothed touching (control_price) "
                        "instead of --price-step: meta-experiment 47")
    e.add_argument("--collision", type=float,
                   help="the score lost for every second touching (default forage2d.COLLISION: a minute of life; "
                        "with --fitness energy, times the drain of walking forward at full speed, default "
                        "forage2d.TOUCH, the judge's)")
    e.add_argument("--net-charge", action="store_true",
                   help="--charge fills from empty net of lying's drain (the mat also feeds the robot lying on it)")
    e.add_argument("--touch-awake", action="store_true",
                   help="only the touching while up and awake costs, not that lying or getting up: its servos "
                        "released, the robot rubs nothing (experiment 129)")
    e.add_argument("--hit", type=float,
                   help="the score lost for a blow, whatever its speed (see forage2d.HIT_SPEED; minutes, default none; "
                        "with --fitness energy batteries, default forage2d.BLOW, the judge's)")
    e.add_argument("--collision-ramp", type=int,
                   help="the price of touching rises geometrically from --collision-from to --collision over this many "
                        "generations (the test is always at --collision): the strict world comes gradually")
    e.add_argument("--collision-from", type=float, default=0.1, help="with --collision-ramp, the price at first")
    e.add_argument("--frontier", action="store_true",
                   help="reflex: also senses the nearest block of the map the camera has hardly looked at")
    e.add_argument("--camera-walls", action="store_true",
                   help="reflex: its camera also gives how far the walls are across its field, put in its map as the "
                        "sonar's echoes are (forage2d.wall_ranges; experiment 77)")
    e.add_argument("--camera-near", action="store_true",
                   help="with --camera-walls (or oracle-camera): the camera cannot see the floor near the robot, as "
                        "the real one (forage2d.WALL_NEAR): a nearer wall reads as that near")
    e.add_argument("--camera-measured", action="store_true",
                   help="with --camera-walls: its walls are off as the real camera's measured errors, lasting with the "
                        "place and missed from afar in places (forage2d.MEASURED_BIAS), not by WALL_NOISE")
    e.add_argument("--occlude", action="store_true",
                   help="reflex with --frontier: the camera's look stops at what its map holds as an obstacle (not "
                        "through walls into the next room)")
    e.add_argument("--occlude-depth", type=float, default=0.0,
                   help="with --occlude: the look goes on this many metres past the first cell its map holds as an "
                        "obstacle, so the far half of a block on a wall is looked at too (experiment 139; default 0: "
                        "it stops there)")
    e.add_argument("--occlude-known", action="store_true",
                   help="with --occlude-depth: past the first cell its map holds as an obstacle the look goes on only "
                        "over cells the map knows, to the first it knows nothing of, so the next room's floor behind "
                        "the wall is not looked at (experiment 140)")
    e.add_argument("--occlude-wall", type=float, default=0.0,
                   help="with --occlude-known: past the first cell its map holds as an obstacle the look first goes "
                        "on over any cells for this many metres (a wall's thickness, at most --occlude-depth), so the "
                        "outer wall's blocks are looked at (experiment 142; default 0: none)")
    e.add_argument("--camera-margin", type=float, default=0.0,
                   help="the map takes the floor free along a camera ray only up to a cell short of its reading over "
                        "1 + this, and a ray that reads no wall looks only that far: a reading may be that much too "
                        "far, or miss a far wall (--camera-measured), and floor held free past a wall lets the way out "
                        "of the flat (issue 57; default 0: up to a cell short of the reading)")
    e.add_argument("--look-near", action="store_true",
                   help="reflex, with --camera-near: a camera ray at its near limit, which says only that something "
                        "is that near or nearer, looks no farther; else its look goes on through what stands there, "
                        "unless the map holds it, out to the tags' reach, and the next room's floor looked at through "
                        "a doorway's jamb, never held free, leads no frontier there with --frontier-free "
                        "(experiment 181)")
    e.add_argument("--look-reach", type=float, default=None, metavar="METRES",
                   help="reflex: the reach within which the brain takes the camera to read the tags: its look, the "
                        "walls it faces and its glances go no farther, as a tag farther off goes unread when the "
                        "camera reads less far (SPIDER_TAG_REACH; experiment 194; default: forage2d.TAG_REACH)")
    e.add_argument("--sonar-cone", action="store_true",
                   help="reflex (and oracle-sonar-map): its map takes the sonar's echo across the sonar's cone, not "
                        "only on its centre line, which closed doorways (fast_reflex.cone, issue 48)")
    e.add_argument("--know-walls", action="store_true",
                   help="reflex: its map starts with the true walls, as a robot that has lived in the flat for days "
                        "would know them (fast_reflex.know_walls; a diagnostic of what mapping costs, issue 48)")
    e.add_argument("--wall-cost", type=int, default=0,
                   help="reflex: a step of its way into a cell its map holds as occupied costs this many free steps "
                        "more, scaled by how sure the map is of it (default 0: as a cell near one; "
                        "fast_reflex.path, issue 49)")
    e.add_argument("--dark-after", type=int, default=1,
                   help="reflex: its memory holds a plate dark once it has stood on it facing its tag, unseen, at this "
                        "many decisions in a row (default 1; the camera misses a lit tag now and then: "
                        "fast_reflex.step, issue 50)")
    e.add_argument("--dark-when-emptied", action="store_true",
                   help="reflex: its memory also holds a plate dark once its charge stops while it still asks to sleep "
                        "on it (the plate has run out: forage2d's --reserve; fast_reflex.step, issue 50)")
    e.add_argument("--clean-map", action="store_true",
                   help="reflex: its map never holds a cell off every true surface as more than unknown, so it has no "
                        "false walls (fast_reflex.on_surfaces; a diagnostic of what they cost, issue 48)")
    e.add_argument("--way-margin", type=int, default=None,
                   help="reflex: its way holds a cell this many cells (0.1 m) round one its map holds as occupied as "
                        "near it, at 1 + PENALTY times a free one's cost (default fast_reflex.INFLATE, 2: the nearest "
                        "cell not near is 0.22 m off, less than the body's radius, so the way can rub a mapped wall; "
                        "3: 0.32 m; fast_reflex.path)")
    e.add_argument("--unknown-cost", type=int, default=1,
                   help="reflex: a step of its way into a cell its map holds no evidence of costs this many free steps "
                        "(default 1: as a free one, so the way cuts through the unseen, where walls not yet mapped "
                        "may stand; fast_reflex.path, issue 49)")
    e.add_argument("--frontier-turn", type=float, default=0.0,
                   help="reflex: choosing the nearest frontier block, a radian off its heading counts as this many "
                        "metres more (default 0: the nearest, which flips behind it as it turns to look; "
                        "fast_reflex.step)")
    e.add_argument("--frontier-reach", action="store_true",
                   help="reflex: the frontier is the unlooked cell cheapest to walk to over its map, at the way's "
                        "prices (--unknown-cost, --way-margin), rather than the nearest block as the crow flies, which "
                        "may lie behind a mapped wall, inside a fixture or outside the flat (fast_reflex.reach; "
                        "issue 55)")
    e.add_argument("--frontier-free", action="store_true",
                   help="reflex, with --frontier-reach: the way to the frontier goes on only from cells its map holds "
                        "free, so the frontier borders the free floor seen (Yamauchi's) and no gap in a wall not yet "
                        "mapped leads to it, as outside the flat (fast_reflex.reach; experiment 137)")
    e.add_argument("--frontier-fallback", action="store_true",
                   help="reflex, with --frontier-free: once no frontier can be reached over the floor its map holds "
                        "free, the frontier is the one reached over the cells it does not hold free too, as when a "
                        "doorway its look marked looked at but its map not free walls the free floor in (fast_reflex."
                        "reach; experiment 166)")
    e.add_argument("--frontier-border", action="store_true",
                   help="reflex, with --frontier-reach: a block's cells not looked at beside a block looked at less "
                        "than UNLOOKED of are frontier too, though their own block is looked at enough, as at a "
                        "doorway whose near side's blocks closed with the cells across it not looked at (fast_reflex."
                        "reach; issue 58)")
    e.add_argument("--frontier-renew", type=float, nargs=2, metavar=("SECONDS", "BATTERY"),
                   help="reflex, with --frontier-reach: once no frontier is left to reach while its memory knows "
                        "fewer plates than its flat has (as its owner would tell it) and its battery is at least "
                        "BATTERY, it forgets the floor it has looked at and looks at it all again, at most once every "
                        "SECONDS; the frontier it then has goes quiet below BATTERY and once it knows every plate: a "
                        "plate whose tag it never read, its floor held looked at, has no frontier leading to it "
                        "(fast_reflex.step; issue 53; experiment 171)")
    e.add_argument("--frontier-reopen", action="store_true",
                   help="reflex, with --frontier-renew: it forgets only how much of each block it has looked at, not "
                        "the floor, so the cells not looked at in blocks looked at enough are frontier again "
                        "(experiment 171)")
    e.add_argument("--frontier-renew-way", type=float, default=None, metavar="BATTERY",
                   help="reflex, with --frontier-renew: the renewed frontier goes quiet too unless the battery spares "
                        "the walk to it and on to the plate held lit nearest it (fast_reflex.WALK seconds of lying a "
                        "metre, as the crow flies) with this battery to spare; with none held lit it is quiet, and the "
                        "robot waits by its plate (fast_reflex.step; experiment 175)")
    e.add_argument("--frontier-face", action="store_true",
                   help="reflex, with --frontier-reach: the camera faces the walls its map holds, and a viewpoint from "
                        "which a wall's side not yet faced (within the camera's reach and slant at which it reads a "
                        "tag) lies 0.5-1.5 m straight ahead is frontier too, where it turns to face it: the floor "
                        "looked at says little of the walls round it, where plates hang (fast_reflex.FACE_RAYS; issue "
                        "53)")
    e.add_argument("--face-price", type=float, default=0.0,
                   help="reflex, with --frontier-face: a viewpoint costs this many metres more than its way, so the "
                        "floor frontier into rooms not yet seen comes before the walls near those seen (inf: a "
                        "viewpoint only once no floor frontier is left; default 0; experiment 151)")
    e.add_argument("--face-until", type=int, default=None, metavar="PLATES",
                   help="reflex, with --frontier-face: the viewpoints are frontier only while its memory knows fewer "
                        "than this many plates (default: at any count, so that knowing every plate it walked on to "
                        "them for hours, experiments 151 to 157; experiment 178)")
    e.add_argument("--face-way", type=float, default=None, metavar="BATTERY",
                   help="reflex, with --frontier-face: a viewpoint is frontier only while its battery spares this over "
                        "the walk to it and on to the plate its memory knows nearest it, lit or dark, as the crow "
                        "flies; else the floor frontier alone is sought (default: at any battery, so that woken on a "
                        "dark plate it walked from viewpoint to viewpoint until its battery ran out, experiment 178; "
                        "experiment 180)")
    e.add_argument("--glance", type=int, default=None, metavar="PLATES",
                   help="reflex, with --frontier-reach: while its memory knows fewer than this many plates, awake, it "
                        "turns on the spot to the side of a wall its camera has not faced that the least turn faces "
                        "(the digest teacher turning only), before it walks on: plates on the walls it passed went "
                        "unseen, the camera looking ahead (fast_reflex.glance; default: never; experiments 189, 190)")
    e.add_argument("--glance-every", type=float, default=0.0, metavar="METRES",
                   help="reflex, with --glance: a sweep of glances starts only once it has walked this many metres "
                        "since the last one ended (default 0: whenever a side is left to face; experiment 190)")
    e.add_argument("--pan", type=float, default=None, metavar="DEGREES",
                   help="reflex: awake and farther than 1 m from every plate its memory knows, its camera turns this "
                        "many degrees (at most 38, the arm's measured turn) off its heading, to the left and to the "
                        "right in turn, looking ahead between, a decision each: plates on the walls it walked along "
                        "went unseen, the camera looking ahead (fast_reflex.FastReflex; default: it looks ahead; "
                        "experiment 193)")
    e.add_argument("--dark-below", type=float, default=None,
                   help="reflex: with its battery below this and no plate its memory holds lit, its senses show the "
                        "plates the memory holds dark, as the explorer teacher's (--teach-explore), with which that "
                        "teacher's pupils learnt (spider.distil records it; default: never; experiment 116)")
    e.add_argument("--dark-fed", type=float, nargs=2, metavar=("BATTERY", "PLATES"), default=None,
                   help="reflex: so too below BATTERY once its memory knows PLATES plates, as the teacher's with "
                        "--dark-fed (spider.distil records it; default: never; experiment 121)")
    e.add_argument("--keep-relight", action="store_true",
                   help="reflex: a plate its memory finds dark while it already holds it dark keeps the relight "
                        "expected, rather than starting the wait again: else a robot that leaves a plate it waited "
                        "on holds it dark for a whole wait more (fast_reflex.step; experiment 121)")
    e.add_argument("--dark-relight", type=float, default=0.0, metavar="WALK",
                   help="reflex, with --dark-below or --dark-fed: of the plates its memory holds dark, its senses show "
                        "the one cheapest to eat from, WALK seconds of lying a metre walked to it as the crow flies "
                        "and the wait left on arrival (fast_reflex.PACE seconds a metre), not the nearest, often the "
                        "one just run out under it, which relights last (experiment 142's films: the battery's "
                        "about 50, the score's about 80, spider.walk_cost; spider.distil records it; default 0: the "
                        "nearest; experiment 145)")
    e.add_argument("--dark-afford", action="store_true",
                   help="reflex, with --dark-relight: of those plates, its senses show the nearest whose cost its "
                        "battery lasts lying (WALK the battery's), as the wait drains it wherever it lies and only "
                        "the walk costs the score; the cheapest only if it lasts none (spider.distil records it; "
                        "experiment 145)")
    e.add_argument("--dark-reserve", type=float, default=None, metavar="BATTERY",
                   help="reflex, with --dark-fed: its senses show the plates its memory holds dark below not "
                        "--dark-fed's BATTERY but what the walk to the nearest of them (fast_reflex.WALK seconds of "
                        "lying a metre) and the wait there for the relight its memory expects take, plus this battery "
                        "to spare; with --teach, the teacher explores fed above that (spider.distil records it; "
                        "experiment 148)")
    e.add_argument("--lit-afford", type=float, default=None, metavar="BATTERY",
                   help="reflex: lying on a plate it knows, its senses do not show a plate its memory holds lit whose "
                        "walk (fast_reflex.WALK seconds of lying a metre) its battery does not last with this battery "
                        "to spare (spider.distil records it; experiment 148)")
    e.add_argument("--lit-afford-price", type=float, default=None, metavar="SECONDS",
                   help="reflex, with --lit-afford: the seconds of lying a metre of that walk costs as the crow flies "
                        "(default: fast_reflex.WALK; spider.distil records it; experiment 172)")
    e.add_argument("--walk-gain", type=float, default=None, metavar="GAIN",
                   help="reflex: each robot prices its walks at its own pace, fast_reflex.WALK and PACE (and the "
                        "prices a metre of --dark-relight and --lit-afford-price) times the square of this over its "
                        "forward gain as its gains have learnt it, which is about the square root of the body's: this "
                        "is the gain learnt in the world whose walks set WALK and PACE (0.83, the nominal world's with "
                        "--real; spider.distil records it; experiment 186; default: every robot at WALK and PACE)")
    e.add_argument("--lit-explore", type=float, default=None, metavar="BATTERY",
                   help="reflex, with the frontier senses: while a frontier is left that its battery reaches (fast_"
                        "reflex.WALK seconds of lying a metre, as the crow flies) with this battery to spare, its "
                        "senses do not show the plates its memory holds lit, so that fed it explores rather than eat "
                        "or lie on a plate it knows (spider.distil records it; experiment 167)")
    e.add_argument("--dark-idle", action="store_true",
                   help="reflex, with the frontier senses: once no frontier is left, its senses show the plates its "
                        "memory holds dark at any battery, so that fed with nothing left to find it goes back to a "
                        "plate to wait there (spider.distil records it; experiment 149)")
    e.add_argument("--dark-hold", type=float, default=None, metavar="SECONDS",
                   help="reflex: its memory holds a plate found dark (or emptied under it) dark this long the first "
                        "time, each time more still the brain's growth times longer (spider.distil records it; "
                        "experiment 152; default: the brain's own)")
    e.add_argument("--dark-lasts", type=float, default=None, metavar="BATTERY",
                   help="reflex, with the frontier senses and the plates held dark sensed: while a frontier is left, "
                        "its senses do not show a plate its memory holds dark whose walk (fast_reflex.WALK seconds of "
                        "lying a metre) and wait for the relight its memory expects its battery does not last with "
                        "this battery to spare; with --teach, the teacher explores once they show none (spider.distil "
                        "records it; experiment 152)")
    e.add_argument("--explore-patience", type=float, nargs=2, default=None, metavar=("METRES", "PLATES"),
                   help="reflex, with the frontier senses: once its memory knows PLATES plates, after more than "
                        "METRES walked for the frontier since it last learnt a plate, its frontier senses go quiet, as "
                        "when none is left, until it learns another (spider.distil records it; experiment 153)")
    e.add_argument("--dark-early", type=float, default=None, metavar="SECONDS",
                   help="reflex: its battery lasting the walk (fast_reflex.WALK seconds of lying a metre) to and the "
                        "wait at none of the plates its memory holds dark, its senses show the nearest held dark this "
                        "long or longer, which may have relit, hungry or not (spider.distil records it; experiment "
                        "164)")
    e.add_argument("--dark-last", type=float, default=None, metavar="BATTERY",
                   help="reflex: lying on a plate its memory holds dark whose relight it expects after the battery "
                        "runs out lying, once the battery lasts the walk (fast_reflex.WALK seconds of lying a metre) "
                        "to the plate held dark whose relight it expects soonest, sooner than its own, with less than "
                        "this battery to spare, its senses show that plate till it lies down again: a last walk "
                        "(spider.distil records it; experiment 199)")
    e.add_argument("--dark-last-relight", type=float, default=None, metavar="SECONDS",
                   help="reflex, with --dark-last: the last walk takes each plate its memory holds dark (the one it "
                        "lies on and those it may walk to) to relight this long after its memory found it dark, the "
                        "world's shortest dark time, rather than at the wait its memory expects, the longest "
                        "(spider.distil records it; experiment 203)")
    e.add_argument("--dark-reserve-any", type=float, default=None, metavar="BATTERY",
                   help="reflex: holding no plate lit, its senses show the plates its memory holds dark also below "
                        "the walk to the nearest of them (fast_reflex.WALK seconds of lying a metre) and the wait "
                        "there for the relight its memory expects, plus this battery to spare, at any count of plates "
                        "known, so that it turns back to wait rather than explore on (spider.distil records it; "
                        "experiment 203)")
    e.add_argument("--know-relight", action="store_true",
                   help="reflex: an oracle, its memory holds each plate it knows that is truly dark till its true "
                        "relight, rather than for the wait it expects (experiment 206)")
    e.add_argument("--dark-lying", action="store_true",
                   help="reflex: its memory finds a plate dark by its tag unseen there only lying on it, as a camera "
                        "sees no tag at its feet (experiment 250)")
    e.add_argument("--map-forget", type=float, metavar="SECONDS",
                   help="reflex: its map fades toward unknown with this time constant, so walls mapped long ago, "
                        "where its position has drifted since, go (experiment 251)")
    e.add_argument("--forgetting", action="store_true",
                   help="reflex: also evolves how long food is gone and how it gives up on a tag found empty")
    e.add_argument("--path", action="store_true",
                   help="reflex: also senses a shortest way over its map to its target (needs numba)")
    e.add_argument("--near-plate", action="store_true",
                   help="reflex: also senses its nearest food's plate at the centimetres docking needs (NEAR_INPUTS)")
    e.add_argument("--sleep", action="store_true",
                   help="reflex with --pad: charges only asleep (a fourth output, senses asleep and charging; "
                        "forage2d.run's sleep); only the time awake counts. --pad is then where (m from a plate; inf: "
                        "anywhere)")
    e.add_argument("--plates-known", action="store_true",
                   help="reflex with --sleep: also senses how many plates its memory knows, lit or dark (KNOWN_INPUTS)")
    e.add_argument("--sense-charged", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2),
                   help="reflex with --sleep: also senses whether its plate has charged it since it lay down "
                        "(CHARGED_INPUTS; kept from an --init that has it); 2: and whether it was charging at the last "
                        "decision")
    e.add_argument("--delay", type=float, help=f"with --sleep: charging starts that long after lying down (s; default "
                                               f"forage2d.SIT {forage2d.SIT:g})")
    e.add_argument("--reliability", type=float, help="with --sleep: the chance a sleep's charging works (default 1)")
    e.add_argument("--heat", choices=("guess", "measured"), default="measured",
                   help="the servos' heat: measured on the robot (standing or treading heats as walking, only lying "
                        "cools) or the old guess (runs before it: guess)")
    e.add_argument("--real", action="store_true",
                   help="the real robot's measured walk, sonar and camera (world2d.REAL_GAINS, forage2d.BLINK)")
    e.add_argument("--reserve", type=float,
                   help="with --sleep: depleting chargers, each holding this many full batteries at most, dark "
                        "while empty (forage2d.run's reserve, issue 35)")
    e.add_argument("--refill", type=float, nargs=2,
                   help=f"with --reserve: a charger refills from empty in a time drawn from these (s; default "
                        f"{REFILL[0]:g} {REFILL[1]:g})")
    e.add_argument("--apart", action="store_true",
                   help="no tag in the camera's sight from another's plate (forage2d.world's apart, issue 35)")
    e.add_argument("--fitness", choices=("awake", "energy"), default="awake",
                   help="awake: minutes awake (with --sleep); energy (with --reserve): the energy gained, in batteries "
                        "(forage2d.run's energy, issue 45). Both less the touching and the blows")
    e.add_argument("--know-chargers", type=float, default=0.0,
                   help="the chance each charger is known from the start, drawn for each arena: where its plate is, "
                        "not whether it is lit, as a robot that has lived there would know (forage2d.run's known, "
                        "experiment 90)")
    e.add_argument("--know-ramp", type=int,
                   help="the chance of --know-chargers fading linearly to none over this many generations, as a robot "
                        "forgetting its flat; the test judges with none")
    e.add_argument("--pad-ramp", type=int,
                   help="the plate's radius narrowing over this many generations, geometrically from --pad-from")
    e.add_argument("--pad-from", type=float, default=6.0, help="with --pad-ramp, the radius at first (m)")
    e.add_argument("--hidden", type=int, default=REFLEX_HIDDEN,
                   help="the reflex's hidden units; more than --init's brain has start with zero weights")
    e.add_argument("--generations", type=int, default=300)
    e.add_argument("--population", type=int, default=16)
    e.add_argument("--episodes", type=int, default=8)
    e.add_argument("--sigma", type=float, default=0.5)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--life", type=float, default=300.0)
    e.add_argument("--foods", type=int, default=4)
    e.add_argument("--charger-area", type=float,
                   help="in a flat (SPIDER_FLAT): a charger per this many m² of its rooms, at least --foods "
                        "(flat.chargers; 12: about the home's density in every flat, experiment 129)")
    e.add_argument("--regrow", type=float, default=30.0)
    e.add_argument("--margin", type=float, default=0.06)
    e.add_argument("--robust", type=float, default=0.5)
    e.add_argument("--seconds", type=float, default=forage2d.HEAT_SECONDS)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--device", default=default_device(), help="torch's: cpu, mps (the Mac's GPU) or cuda")
    for name in ("score", "show", "film"):
        s = sub.add_parser(name)
        s.add_argument("brain", help="a champion.npz, 'start' for the planner's hand-set weights, 'hand' for the "
                                      "baseline's untuned rules or 'oracle' for the teacher that knows the world")
        if name == "score":
            s.add_argument("--episodes", type=int, default=1024,
                           help=f"arenas from {EPISODE_BASE}; 0: evolution's {len(TEST_SEEDS)} test seeds")
            s.add_argument("--first", type=int, default=0,
                           help="start that many arenas on (to split a slow score, the oracles', into parallel parts)")
            s.add_argument("--each", metavar="TSV",
                           help="also write every arena's numbers there, a row an arena and world (for spider.paired)")
        if name == "film":
            s.add_argument("seed", type=int, help=f"the arena (score's are from {EPISODE_BASE})")
            s.add_argument("gif", help='"-": none (with --trace)')
            s.add_argument("--trace", metavar="CSV", help="also write its decisions there (write_trace)")
            s.add_argument("--maps", metavar="NPZ",
                           help="with --trace, also save there what its memory held at the decisions nearest --map-at "
                                "(t, and GRID x GRID cells: grid, the map; looked; faced, fast_reflex's wall sides "
                                "faced, a bit a side, none without --frontier-face or --glance; cell; extent: cell "
                                "(i, j) spans x from i * cell - extent, y from j * cell - extent)")
            s.add_argument("--map-at", type=float, nargs="+", metavar="SECONDS")
            s.add_argument("--nominal", action="store_true", help="the nominal world, not the robust one")
            s.add_argument("--every", type=float, default=3.0, help="simulated seconds per frame")
            s.add_argument("--fps", type=float, default=15.0)
            s.add_argument("--title")
            s.add_argument("--episodes", type=int, default=0,
                           help="score's --episodes: run the arena in the batch score ran it in, as alone it draws "
                                "other noise (score_batch); 0: alone")
            s.add_argument("--first", type=int, default=0, help="score's --first")
        if name == "show":
            s.add_argument("svg")
            s.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS[:4])
            s.add_argument("--robust", action="store_true")
        s.add_argument("--model")
        s.add_argument("--life", type=float)
        s.add_argument("--foods", type=int)
        s.add_argument("--charger-area", type=float,
                       help="in a flat: a charger per this many m² of its rooms, at least --foods (flat.chargers; "
                            "default: the run's)")
        s.add_argument("--regrow", type=float)
        s.add_argument("--margin", type=float)
        s.add_argument("--seconds", type=float)
        s.add_argument("--changing", action="store_true", default=None, help="score in the changing world")
        s.add_argument("--still", dest="changing", action="store_false", help="score in the still world")
        s.add_argument("--harder", dest="changing", action="store_const", const="harder",
                       help="score in the harder changing world")
        s.add_argument("--alone", dest="changing", action="store_const", const="alone",
                       help="score with one tag by a barrier every episode")
        s.add_argument("--roam", dest="changing", action="store_const", const="roam",
                       help="score with one tag at a time, moving to another wall every few minutes")
        s.add_argument("--mixed", dest="changing", action="store_const", const="mixed",
                       help="score with half the episodes --roam, half --alone")
        s.add_argument("--gap", type=float, help="the barriers' gap (m)")
        s.add_argument("--standoff", type=float, help="every tag this far (m) from its wall")
        s.add_argument("--pad", type=float, help="the food a dock: its plate's radius (m)")
        s.add_argument("--rest", type=float, help="with --pad: charging only moving less than this")
        s.add_argument("--charge", type=float, help="with --pad: seconds to fill from empty")
        s.add_argument("--start-charge", type=float, nargs=2, metavar=("LOW", "HIGH"),
                       help="each life's battery at the start, drawn between these (default 0.6 1.0)")
        s.add_argument("--dock-out", type=float, help="with --pad: the plate's centre this far (m) from its tag")
        s.add_argument("--camera-lag", type=float, help="the brain sees the camera's view of that many seconds ago")
        s.add_argument("--plate-clear", type=float, help="with --pad: no barrier post nearer than this (m) to a plate's centre")
        s.add_argument("--collision", type=float, help="the score lost for every second touching (default: the run's, "
                                                                     "or forage2d.run's with a budget; see evolve's)")
        s.add_argument("--net-charge", action="store_true", default=None,
                       help="--charge fills from empty net of lying's drain (default: the run's)")
        s.add_argument("--touch-awake", action="store_true", default=None,
                       help="only the touching while up and awake costs, not that lying or getting up (default: the "
                            "run's)")
        s.add_argument("--hit", type=float, help="the score lost for every blow (default: the run's)")
        s.add_argument("--sleep", action="store_true", default=None, help="charging only asleep (default: the run's)")
        s.add_argument("--delay", type=float, help="with --sleep: charging that long after lying down (s)")
        s.add_argument("--reliability", type=float, help="with --sleep: the chance a sleep's charging works")
        s.add_argument("--heat", choices=("guess", "measured"), help="the servos' heat (default: the run's)")
        s.add_argument("--reserve", type=float, help="with --sleep: depleting chargers (default: the run's)")
        s.add_argument("--refill", type=float, nargs=2, help="with --reserve: refilling times (s; default: the run's)")
        s.add_argument("--real", action="store_true", default=None,
                       help="the real robot's measured walk, sonar and camera (default: the run's)")
        s.add_argument("--apart", action="store_true", default=None,
                       help="no tag in sight from another's plate (default: the run's)")
        s.add_argument("--camera-walls", action="store_true", default=None,
                       help="reflex: its camera also gives how far the walls are across its field, put in its map "
                            "(evolve's --camera-walls; default: the run's)")
        s.add_argument("--camera-near", action="store_true", default=None,
                       help="the camera's walls cannot be nearer than forage2d.WALL_NEAR (default: the run's)")
        s.add_argument("--camera-measured", action="store_true", default=None,
                       help="the camera's walls are off as the real camera's measured errors "
                            "(forage2d.MEASURED_BIAS; default: the run's)")
        s.add_argument("--sonar-cone", action="store_true", default=None,
                       help="the map takes the sonar's echo across its cone (evolve's --sonar-cone; default: the "
                            "run's)")
        s.add_argument("--know-walls", action="store_true", default=None,
                       help="reflex: its map starts with the true walls (evolve's --know-walls; default: the run's)")
        s.add_argument("--wall-cost", type=int, default=None,
                       help="reflex: the way's wall cost (evolve's --wall-cost; default: the run's)")
        s.add_argument("--dark-after", type=int, default=None,
                       help="reflex: the misses in a row that hold a plate dark (evolve's --dark-after; default: the "
                            "run's)")
        s.add_argument("--dark-when-emptied", action="store_true", default=None,
                       help="reflex: its memory also holds a plate dark once its charge stops under it (evolve's "
                            "--dark-when-emptied; default: the run's)")
        s.add_argument("--clean-map", action="store_true", default=None,
                       help="reflex: its map has no false walls (evolve's --clean-map; default: the run's)")
        s.add_argument("--way-margin", type=int, default=None,
                       help="reflex: the way's margin round an obstacle, in cells (evolve's --way-margin; default: the "
                            "run's)")
        s.add_argument("--unknown-cost", type=int, default=None,
                       help="reflex: what a step of the way into an unseen cell costs, in free steps (evolve's "
                            "--unknown-cost; default: the run's)")
        s.add_argument("--frontier-turn", type=float, default=None,
                       help="reflex: metres a radian off the heading adds to a frontier block's distance (evolve's "
                            "--frontier-turn; default: the run's)")
        s.add_argument("--frontier-reach", action="store_true", default=None,
                       help="reflex: the frontier is the unlooked cell cheapest to walk to (evolve's --frontier-reach; "
                            "default: the run's)")
        s.add_argument("--frontier-free", action="store_true", default=None,
                       help="reflex: walked to over the floor its map holds free (evolve's --frontier-free; default: "
                            "the run's)")
        s.add_argument("--frontier-fallback", action="store_true", default=None,
                       help="reflex, with --frontier-free: once none is reached so, over the cells its map does not "
                            "hold free too (evolve's --frontier-fallback; default: the run's; experiment 166)")
        s.add_argument("--frontier-border", action="store_true", default=None,
                       help="reflex: a block's cells not looked at beside an open block are frontier too (evolve's "
                            "--frontier-border; default: the run's; issue 58)")
        s.add_argument("--frontier-renew", type=float, nargs=2, metavar=("SECONDS", "BATTERY"), default=None,
                       help="reflex: with no frontier left while fewer plates are known than the flat has, the floor "
                            "looked at is forgotten with BATTERY or more, at most once every SECONDS (evolve's "
                            "--frontier-renew; default: the run's; experiment 171)")
        s.add_argument("--frontier-reopen", action="store_true", default=None,
                       help="reflex: with --frontier-renew, only the blocks' counts are forgotten, not the floor looked "
                            "at (evolve's --frontier-reopen; default: the run's; experiment 171)")
        s.add_argument("--frontier-renew-way", type=float, default=None, metavar="BATTERY",
                       help="reflex: with --frontier-renew, the renewed frontier goes quiet unless the battery spares "
                            "the walk to it and on to the plate held lit nearest it with this to spare (evolve's "
                            "--frontier-renew-way; default: the run's; experiment 175)")
        s.add_argument("--frontier-face", action="store_true", default=None,
                       help="reflex: a viewpoint of a wall not yet faced is frontier too (evolve's --frontier-face; "
                            "default: the run's; issue 53)")
        s.add_argument("--face-price", type=float, default=None,
                       help="reflex, with --frontier-face: a viewpoint's price in metres over its way (evolve's "
                            "--face-price; inf: only once no floor frontier is left; default: the run's)")
        s.add_argument("--face-until", type=int, default=None, metavar="PLATES",
                       help="reflex, with --frontier-face: the viewpoints are frontier only while its memory knows "
                            "fewer than this many plates (evolve's --face-until; default: the run's; experiment 178)")
        s.add_argument("--face-way", type=float, default=None, metavar="BATTERY",
                       help="reflex, with --frontier-face: a viewpoint is frontier only while its battery spares this "
                            "over the walk to it and on to the nearest plate its memory knows (evolve's --face-way; "
                            "default: the run's; experiment 180)")
        s.add_argument("--glance", type=int, default=None, metavar="PLATES",
                       help="reflex, with --frontier-reach: while its memory knows fewer than this many plates, it "
                            "turns to face the walls it passed (evolve's --glance; default: the run's; experiment "
                            "190)")
        s.add_argument("--glance-every", type=float, default=None, metavar="METRES",
                       help="reflex, with --glance: the metres walked between sweeps of glances (evolve's "
                            "--glance-every; default: the run's; experiment 190)")
        s.add_argument("--pan", type=float, default=None, metavar="DEGREES",
                       help="reflex: its camera turns this many degrees off its heading, to the left and to the "
                            "right in turn (evolve's --pan; default: the run's; experiment 193)")
        s.add_argument("--occlude", action="store_true", default=None,
                       help="reflex with --frontier: the camera's look stops at what its map holds as an obstacle "
                            "(evolve's --occlude; default: the run's)")
        s.add_argument("--occlude-depth", type=float, default=None,
                       help="with --occlude: the look goes on this many metres past the first obstacle (evolve's "
                            "--occlude-depth; default: the run's)")
        s.add_argument("--occlude-known", action="store_true", default=None,
                       help="with --occlude-depth: past the first obstacle the look goes on only over cells the map "
                            "knows (evolve's --occlude-known; default: the run's)")
        s.add_argument("--occlude-wall", type=float, default=None,
                       help="with --occlude-known: past the first obstacle the look first goes on over any cells for "
                            "this many metres (evolve's --occlude-wall; default: the run's)")
        s.add_argument("--camera-margin", type=float, default=None,
                       help="the map takes the floor free along a camera ray only up to a cell short of its reading "
                            "over 1 + this (evolve's --camera-margin; default: the run's)")
        s.add_argument("--look-near", action="store_true", default=None,
                       help="reflex, with --camera-near: a camera ray at its near limit looks no farther (evolve's "
                            "--look-near; default: the run's; experiment 181)")
        s.add_argument("--look-reach", type=float, default=None, metavar="METRES",
                       help="reflex: its look, the walls it faces and its glances go no farther than this (evolve's "
                            "--look-reach; default: the run's; experiment 194)")
        s.add_argument("--dark-below", type=float, default=None,
                       help="reflex: hungry below this battery, its senses show the plates its memory holds dark "
                            "(evolve's --dark-below; default: the run's)")
        s.add_argument("--dark-fed", type=float, nargs=2, metavar=("BATTERY", "PLATES"), default=None,
                       help="reflex: so too below BATTERY once its memory knows PLATES plates; with --teach, the "
                            "teacher's senses, so that, exploring fed, it goes back to a plate as it gets hungry "
                            "(evolve's --dark-fed; default: the run's; experiment 121)")
        s.add_argument("--keep-relight", action="store_true", default=None,
                       help="reflex: a plate its memory finds dark again keeps the relight expected (evolve's "
                            "--keep-relight; default: the run's)")
        s.add_argument("--dark-relight", type=float, default=None, metavar="WALK",
                       help="reflex: of the plates its memory holds dark, its senses show the one cheapest to eat "
                            "from, WALK seconds of lying a metre walked to it; with --teach, the teacher's senses "
                            "(evolve's --dark-relight; default: the run's; experiment 145)")
        s.add_argument("--dark-afford", action="store_true", default=None,
                       help="reflex, with --dark-relight: the nearest of those plates whose cost its battery lasts "
                            "lying, the cheapest only if it lasts none (evolve's --dark-afford; default: the run's; "
                            "experiment 145)")
        s.add_argument("--dark-reserve", type=float, default=None, metavar="BATTERY",
                       help="reflex, with --dark-fed: hungry below the walk to the nearest plate held dark and the "
                            "wait there plus this; with --teach, the teacher explores fed above it (evolve's "
                            "--dark-reserve; default: the run's; experiment 148)")
        s.add_argument("--lit-afford", type=float, default=None, metavar="BATTERY",
                       help="reflex: lying on a plate, its senses hide a plate held lit whose walk its battery does "
                            "not last with this to spare (evolve's --lit-afford; default: the run's; experiment 148)")
        s.add_argument("--lit-afford-price", type=float, default=None, metavar="SECONDS",
                       help="reflex, with --lit-afford: the seconds of lying a metre of that walk costs (evolve's "
                            "--lit-afford-price; default: the run's; experiment 172)")
        s.add_argument("--walk-gain", type=float, default=None, metavar="GAIN",
                       help="reflex: each robot prices its walks at its own pace, by the square of this over its "
                            "forward gain learnt (evolve's --walk-gain; default: the run's; experiment 186)")
        s.add_argument("--dark-idle", action="store_true", default=None,
                       help="reflex: once no frontier is left, its senses show the plates held dark at any battery "
                            "(evolve's --dark-idle; default: the run's; experiment 149)")
        s.add_argument("--dark-hold", type=float, default=None, metavar="SECONDS",
                       help="reflex: its memory holds a plate dark this long at its first miss (evolve's --dark-hold; "
                            "default: the run's; experiment 152)")
        s.add_argument("--dark-lasts", type=float, default=None, metavar="BATTERY",
                       help="reflex: while a frontier is left, its senses hide a plate held dark whose walk and wait "
                            "its battery does not last with this to spare, and the teacher explores once they show "
                            "none (evolve's --dark-lasts; default: the run's; experiment 152)")
        s.add_argument("--explore-patience", type=float, nargs=2, default=None, metavar=("METRES", "PLATES"),
                       help="reflex: once its memory knows PLATES plates, after more than METRES walked for the "
                            "frontier since it last learnt a plate, its frontier senses go quiet until it learns "
                            "another (evolve's --explore-patience; default: the run's; experiment 153)")
        s.add_argument("--dark-early", type=float, default=None, metavar="SECONDS",
                       help="reflex: its battery lasting the walk to and the wait at none of the plates held dark, "
                            "its senses show the nearest held dark this long or longer (evolve's --dark-early; "
                            "default: the run's; experiment 164)")
        s.add_argument("--dark-last", type=float, default=None, metavar="BATTERY",
                       help="reflex: lying on a plate held dark whose relight its memory expects after the battery "
                            "runs out, once the battery lasts the walk to the plate held dark expected to relight "
                            "soonest with less than this to spare, its senses show that plate (evolve's --dark-last; "
                            "default: the run's; experiment 199)")
        s.add_argument("--dark-last-relight", type=float, default=None, metavar="SECONDS",
                       help="reflex, with --dark-last: the last walk takes each plate held dark to relight this long "
                            "after its memory found it dark (evolve's --dark-last-relight; default: the run's; "
                            "experiment 203)")
        s.add_argument("--dark-reserve-any", type=float, default=None, metavar="BATTERY",
                       help="reflex: holding no plate lit, hungry also below the walk to the nearest plate held dark "
                            "and the wait there plus this, at any count of plates known (evolve's --dark-reserve-any; "
                            "default: the run's; experiment 203)")
        s.add_argument("--know-relight", action="store_true", default=None,
                       help="reflex: an oracle, its memory holds each plate it knows that is truly dark till its true "
                            "relight (evolve's --know-relight; default: the run's; experiment 206)")
        s.add_argument("--dark-lying", action="store_true", default=None,
                       help="reflex: its memory finds a plate dark by its tag unseen there only lying on it "
                            "(evolve's --dark-lying; default: the run's; experiment 250)")
        s.add_argument("--map-forget", type=float, metavar="SECONDS",
                       help="reflex: its map fades toward unknown with this time constant (evolve's --map-forget; "
                            "default: the run's; experiment 251)")
        s.add_argument("--lit-explore", type=float, default=None, metavar="BATTERY",
                       help="reflex: while a frontier is left that its battery reaches with this battery to spare, "
                            "its senses do not show the plates held lit (evolve's --lit-explore; default: the run's; "
                            "experiment 167)")
        s.add_argument("--fitness", choices=("awake", "energy"),
                       help="the score: minutes awake or the energy gained (evolve's --fitness; default: the run's; "
                            "with energy the oracles harvest, spider/oracle.py)")
        s.add_argument("--know-chargers", type=float,
                       help="the chance each charger is known from the start (evolve's --know-chargers; default: the "
                            "run's); oracle-seen with 1 is a resident: it knows every wall and plate, not which is lit")
        s.add_argument("--explore-above", type=float,
                       help="an oracle's '-explorer': it explores with the battery above this share of full, and "
                            "below it lies down on a plate at once ('-settled' only that; default: spider/oracle.py's "
                            "EXPLORE_ABOVE)")
        s.add_argument("--threads", type=int, help="at most that many threads (default: every core)")
        s.add_argument("--device", default="cpu",
                       help="torch's; the CPU as evolution's, since the episodes are chaotic and another device's "
                            "rounding sends them apart (experiment 44)")
        s.add_argument("--horizon", type=int, default=HORIZON, help="decisions imagined ahead (ablation)")
        s.add_argument("--forget", action="store_true", help="no memory of the world (ablation)")
        s.add_argument("--teach", action="store_true",
                       help="a reflex's digest teacher (issue 42, fast_reflex.teach) acts instead, on the inputs and "
                            "memory of the brain's network")
        s.add_argument("--teach-explore", type=float, default=None,
                       help="with --teach: the battery (0-1) above which the teacher explores rather than waits while "
                            "no plate it knows is lit (default: never; fast_reflex.teach)")
        s.add_argument("--teach-explore-until", type=float, default=None,
                       help="with --teach-explore: the plates the teacher must know (lit or dark) to stop exploring "
                            "(default: it never stops; fast_reflex.teach)")
        s.add_argument("--teach-explore-fed", type=float, default=None,
                       help="with --teach: a second battery above which the teacher explores, as --teach-explore, "
                            "while it knows fewer plates than --teach-explore-fed-until (default: never; "
                            "experiment 120)")
        s.add_argument("--teach-explore-fed-until", type=float, default=None,
                       help="with --teach-explore-fed: the plates that stop that exploring (default: it never stops)")
        s.add_argument("--teach-wait", type=float, default=None,
                       help="with --teach: the battery above which the teacher, asleep on a plate that charged it, "
                            "waits for it to relight, getting up only as a charge stops (default: never; "
                            "fast_reflex.teach)")
        s.add_argument("--teach-wait-far", type=float, default=None, metavar="BATTERY",
                       help="with --teach-wait: the battery above which the teacher waits so when the plate it would "
                            "get up for lies 4 m or farther along its way (default: --teach-wait's; fast_reflex.teach; "
                            "experiment 183)")
        s.add_argument("--teach-hold-rise", type=int, default=None, metavar="DECISIONS",
                       help="with --teach-wait: the teacher holds its call to get up, made as a charge stops, for that "
                            "many decisions more while the robot lies; it acts the same (the robot gets up meanwhile), "
                            "but teaches a pupil those decisions as the stop (fast_reflex.teach; experiment 131)")
        s.add_argument("--teach-lie-within", type=float, default=None, metavar="METRES",
                       help="with --teach: how near the centre it believes a plate's the teacher must be to lie down "
                            "on it (default: fast_reflex.ON_PLATE, 0.1; experiment 248)")
        s.add_argument("--teach-stay", type=float, default=None, metavar="BATTERY",
                       help="with --teach: the battery below which the teacher, lying on a plate, gets up for no plate "
                            "held lit 4 m or farther, waiting for its own to relight (default: never; "
                            "fast_reflex.teach; experiment 143)")
    args = parser.parse_args()
    {"collect": collect, "train": train, "evolve": evolve, "score": score, "show": show, "film": film}[args.command](args)


if __name__ == "__main__":
    main()
