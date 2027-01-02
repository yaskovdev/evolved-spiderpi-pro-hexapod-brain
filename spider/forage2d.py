"""
Foraging in the flat world: the first drive beyond wandering, homeostasis (wiki, Goals and plan). The robot has a
virtual battery that drains even at rest and faster when walking; it refills by "eating": standing close to one of the
AprilTags ("food") on the walls, facing it, for EAT seconds. A tag just eaten is gone for REGROW seconds (on the robot,
the tag detector ignores it as long), so the robot has to find the other one. The fitness is how long it lives, minus
COLLISION for every second touching something; the brain sees the battery's charge, never the rule.

The senses: the sonar, as in spider/world2d.py, and the camera: the nearest tag it sees (within its field of view and
reach, not too slanted, not hidden behind an obstacle), as whether it sees one, its bearing and its distance. The robot
moves as the disc of the flat world (world2d.Discs, omni3's speeds and errors), the brain decides every DECIDE seconds.

With --heat, a second need: fatigue. The servos warm towards the room's temperature (ROOM, a different one in every
episode) + STAND_RISE standing and up to WALK_RISE more walking flat out, with the time constant HEAT_TAU; at HOT their
protection stops the robot until they cool to COOLED (the battery drains on). The brain sees the temperature as a
seventh input. HEAT_TAU is from one measurement, the servos cooling from 33.1 to 31.9 °C in 3 minutes of rest in a
room of about 26.6 °C (robot session 0); the rest are guesses.

With --heat measured, the heat as measured on the robot (heat session 2, robot/captures/heat-20261209), for its hottest
servo: two parts, a fast one (FAST_TAU) and a slow one (SLOW_TAU), both warming towards ROOM + RISE while the robot
stands or walks (standing heats it as much as walking, and the gait treads at any command), cooling towards ROOM while
it lies with its servos released: asleep, and while overheated, from MEASURED_HOT until MEASURED_COOLED.

    python -m spider.forage2d evolve --run runs/forage2d-1
    python -m spider.forage2d score runs/forage2d-1/champion.npz
    python -m spider.forage2d show runs/forage2d-1/champion.npz forage.svg
"""
import argparse
import collections
import json
import math
import os
import pickle
import statistics
import time
from pathlib import Path

import numpy as np

from spider.seeds import TRAIN_END
from spider import provenance

from spider import world2d
from spider.world2d import DECIDE, DT, RADIUS, SONAR_MAX, Discs, arenas

SECONDS = 240.0
FOODS = 2
# The battery lasts LIFE seconds treading in place (the gait never stops, so no command is the cheapest), less the
# harder it walks: the drain grows as DRAIN's (turn, forward, sideways) times the command squared, the servos' summed
# squared torque in MuJoCo (spider/drift_check.py, omni5, wiki experiment 64), what their copper losses follow.
LIFE = 120.0
DRAIN = np.array([0.30, 0.87, 0.55])
# Lying with the servos released (asleep, or overheated in the measured heat), only the Pi, the board and the servos'
# electronics drain it. A guess from the heat session's voltages (robot/captures/heat-20261209): about 5 A walking,
# 0.7-0.9 A lying, 1.87 times treading at full speed; to be measured on the bench supply.
LYING_DRAIN = 0.3
# SPIDER_BATTERY="TURN,FORWARD,SIDEWAYS,LYING" puts other costs in DRAIN's and LYING_DRAIN's place (experiment 241: the
# robot's battery session of 2026-12-26 measured about 0.07, 0.35, 0.20 and 0.11). The teacher's own estimates
# (fast_reflex.WALK, PACE) stay as they are.
if os.environ.get("SPIDER_BATTERY"):
    *_costs, LYING_DRAIN = (float(x) for x in os.environ["SPIDER_BATTERY"].split(","))
    DRAIN = np.array(_costs)
    assert DRAIN.shape == (3,), "SPIDER_BATTERY takes turn, forward, sideways and lying"
EAT = 3.0
EAT_RANGE = 0.5
REGROW = 60.0
# A dock's plate: its centre this far (m) out from its tag, where the robot stands clear of the wall.
DOCK = 0.42
CAMERA_X = 0.1
# Half the camera's horizontal field of view (robot/tag_camera.py FOV, measured on the robot 2026-12-12).
FIELD = math.radians(73.0 / 2)
# The arm's base (servo 21) turns the camera at most this far either way of the body's heading, freely at rest and in
# the camera's walking pose (wiki Robot-sessions, 2026-12-13): a brain whose commands have a fifth column turns the
# camera by it (radians) for its next look (run; fast_reflex's --pan, experiment 193).
PAN_LIMIT = math.radians(38.0)
# A tag is read within REACH (m) and at most SLANT off its face: assumed, not measured (wiki Flat-world), and the robot
# holds its detector to it (robot/live_brain.py). SPIDER_TAG_REACH (m) and SPIDER_TAG_SLANT (degrees) change the
# reading for a diagnostic (experiment 173): what reading the tags farther or more slantwise would be worth. The
# arenas' tags are placed (in_sight) and the camera's walls read (WALL_REACH) by the assumed TAG_REACH and TAG_SLANT
# either way, so the arenas stay the same.
TAG_REACH = 2.0
TAG_SLANT = math.radians(60.0)
REACH = float(os.environ.get("SPIDER_TAG_REACH") or TAG_REACH)
SLANT = math.radians(float(os.environ["SPIDER_TAG_SLANT"])) if os.environ.get("SPIDER_TAG_SLANT") else TAG_SLANT
# SPIDER_MATS: the chargers are mats on the floor anywhere in a flat (spider/flat.py arena), seen by the camera with no
# tag (experiment 215; wiki Robot-sessions, Mat session): within REACH from any side (no SLANT), not nearer than
# MAT_NEAR ahead of the eye along the camera's axis (in_mat_sight), the plate the mat itself (DOCK 0); the brain's
# normal is the line of sight (mat to eye). MAT_NEAR is robot/mat_detector.py's CLOSEST: nearer, the frame holds the
# robot's own legs and claws, and the real detector finds no mat there (the disc 0.45-0.5 m ahead, big in the frame,
# went unseen in walks 6 and 7 of exp262; exp264).
MATS = bool(os.environ.get("SPIDER_MATS"))
MAT_NEAR = 0.6
# SPIDER_MATS_DARK: the camera sees an emptied (dark) mat too, as a real camera sees the foil powered or not; the brain
# is told the nearest dark mat in sight apart (mat_which, mat_bearing, mat_distance; -1 none), not that it is lit
# (experiment 221). Its own generator, so the rest of the world draws as without it.
MATS_DARK = MATS and bool(os.environ.get("SPIDER_MATS_DARK"))
# SPIDER_STOCK_UNSEEN=1 (the judge's; task-and-progress.md: mats never vanish, whether one is full is not seen): a mat
# emptied (dark, run's reserve) stays in the camera's sight, and the brain's contact signal (its "charging") is its
# belly on a mat (within the pad, lying, --mat's flicker and reliability), empty or not; it charges only from stock.
STOCK_UNSEEN = bool(os.environ.get("SPIDER_STOCK_UNSEEN"))
# SPIDER_SENSORS_ONLY=1 (the judge's; task-and-progress.md: the judged brain sees only the robot's sensors): the brain
# is not told the world's truth, its score so far or the mats known from the start (run's truth, score, known; run
# refuses --know-chargers), so a brain that reads them fails; ceiling analysis runs without it.
SENSORS_ONLY = bool(os.environ.get("SPIDER_SENSORS_ONLY"))
# SPIDER_VOLTAGE_NOISE=SD: the brain is told its battery as the voltage reads it, the true charge plus a normal error
# of SD batteries a decision, independent, no sag under load (AGENTS.md's soft judge). runs/battery1: 0.019 V a reading
# (second differences over the session, pooled) over 1.83 V from full to empty at rest, 0.0106. Its own generator, so
# the rest of the world draws as without it. Unset: the true charge.
VOLTAGE_NOISE = float(os.environ.get("SPIDER_VOLTAGE_NOISE") or 0)
# SPIDER_MATS_MOVE="NEAR,FAR[,EARLY,LATE]": each arena's owner moves one mat once, NEAR to FAR m, at a time between
# EARLY and LATE s (default 3600 and 18000; spider.flat.mat_moves). Owners move them weekly to monthly (the user's
# guess): one move in an episode of hours is a stress.
MATS_MOVE = [float(v) for v in os.environ["SPIDER_MATS_MOVE"].split(",")] if os.environ.get("SPIDER_MATS_MOVE") \
    else None
if MATS:
    SLANT, DOCK = math.pi, 0.0
# SPIDER_MAT_NOISE="BEARING,DISTANCE" (with SPIDER_MATS): the brain is told each mat it sees (lit or dark) off by a
# normal error, BEARING degrees and DISTANCE a fraction of the distance (sds), as the real detector reads the green disc
# (exp245: bearing within 4°, distance within 8 %); its own generator, so the rest of the world draws as without it.
# Unset: told exactly.
MAT_NOISE = tuple(float(v) for v in os.environ["SPIDER_MAT_NOISE"].split(",")) \
    if os.environ.get("SPIDER_MAT_NOISE") else None
assert MAT_NOISE is None or (MATS and len(MAT_NOISE) == 2), "SPIDER_MAT_NOISE takes a bearing and a distance, with mats"
# SPIDER_ODOMETRY="SCALE,GYRO,CREEP": the brain is told its pose dead-reckoned, not the true one (experiment 216): each
# arena draws its step's scale error (normal, SCALE a fraction), its gyro's bias (normal, GYRO in °/s; measured after
# standing still 0.08 °/s, wiki Robot-sessions, Camera session) and a creep the step count misses (normal, CREEP m/s
# along and across the body), the last two only while awake (lying, the heading is held). An optional fourth, GAIT
# (°/s), draws the gyro's further bias while walking, one for each kind of walking (turning left, turning right, walking
# forward, back or sideways), as the Gyro session measured (-0.15 °/s turning left, +0.3 right; wiki Robot-sessions);
# its own generator, so the rest draws as without it. Unset: the true pose.
ODOMETRY = tuple(float(v) for v in os.environ["SPIDER_ODOMETRY"].split(",")) if os.environ.get("SPIDER_ODOMETRY") \
    else None
# SPIDER_GYRO_SCALE="MEAN,SD" (with SPIDER_ODOMETRY): the gyro reads each turn off by a scale of its arena's own, a
# fraction drawn normal (MEAN, SD; its own generator). The Overhead session (wiki Robot-sessions) read both ways' turns
# short by about 0.8 % (-0.21 °/s turning left at 27 °/s, +0.20 right), as the Gyro session did: a scale, not two biases.
GYRO_SCALE = tuple(float(v) for v in os.environ["SPIDER_GYRO_SCALE"].split(",")) \
    if os.environ.get("SPIDER_GYRO_SCALE") else None
# SPIDER_STALL="DELAY[,REWIND]" (with SPIDER_ODOMETRY): the step count does not see a stall. Pushing on something, the real
# robot's legs walk on and its dead reckoning with them (exp253's walk 3 slid 1.9 m into a chair), till its stall
# detector (the pitch gyro calming, exp255: 2.2 s median) stops it. So while it touches, the first DELAY s the pose
# advances as the gait walks free (its velocity), then as the body (not at all, pressed on a wall). 99999: never found.
# A second field, REWIND: when found, 1 takes back what the stall added to the pose since it began (the best case: the
# robot cannot tell a slide along the wall from the stall's own steps), 2 the whole walk of those DELAY s (as
# robot/live_brain.py --stall rewind does, the true slide too; exp257). A third, SLOW: a contact is a stall only while
# the body moves slower than SLOW times the gait's free walk (the pitch calms only when it stops, exp255; exp258), not
# sliding along a wall. Unset: the pose follows the body always, as if every stall were found at once.
STALL = tuple(float(v) for v in os.environ["SPIDER_STALL"].split(",")) if os.environ.get("SPIDER_STALL") else None
# SPIDER_RECORD_FROM=SECONDS: a record (a film, its trace) holds only the steps from then on (rounded down to a
# decision), its track's "from" saying when it begins: a film of the last minutes of a days-long life, whose whole
# record would not fit in memory (issue 72).
RECORD_FROM = float(os.environ.get("SPIDER_RECORD_FROM") or 0.0)
# SPIDER_DOORS="MEAN,SHUT" (with SPIDER_FLAT): every door of the flat but the balcony's (spider/flat.py swinging) opens
# and shuts during a life, wholly, at random: each door, in each arena on its own, a two-state Markov process whose
# spells shut and open last exponential times of means 2 MEAN SHUT and 2 MEAN (1 - SHUT) s, so that it switches every
# MEAN s on average and is shut SHUT of the time; it starts shut with the chance SHUT (its first spell as long as any,
# the process being memoryless). A door does not shut on the robot: while the robot's disc overlaps one of its posts
# (or comes within run's margin), its shutting waits. The starts and plates are placed with the doors open (flat.worlds),
# and the brain is told nothing: it finds a door shut or open by its senses. Unset: the doors as SPIDER_FLAT_CLOSED says,
# for the life.
DOORS = tuple(float(v) for v in os.environ["SPIDER_DOORS"].split(",")) if os.environ.get("SPIDER_DOORS") else None
if DOORS is not None:
    assert len(DOORS) == 2 and DOORS[0] > 0 and 0 <= DOORS[1] <= 1, "SPIDER_DOORS takes the mean s between a " \
                                                                    "door's switches and the share of time shut"


def gait_kind(command):
    """Each robot's kind of walking by its command (n x 3: turn, forward, sideways): 0 turning left, 1 turning right
    (the turn the largest part), 2 walking, -1 standing."""
    turn, walk = np.abs(command[:, 0]), np.maximum(np.abs(command[:, 1]), np.abs(command[:, 2]))
    return np.where((turn > 0) & (turn >= walk), np.where(command[:, 0] > 0, 0, 1), np.where(walk > 0, 2, -1))
MISS = 0.1
# SPIDER_MAT="PAD,RELIABILITY,FLICKER[,MISS]": the charging mat's properties not known yet, in place of the brain's
# world's (experiment 244): PAD how near its centre the robot's centre must lie (m), RELIABILITY the chance a lying down
# there makes contact, FLICKER the chance the contact (and the sensed "charging") drops for a decision while lying on
# it, MISS the chance the camera misses a mat in sight. Flicker draws from its own generator, so the rest of the world
# draws as without it.
MAT = tuple(float(v) for v in os.environ["SPIDER_MAT"].split(",")) if os.environ.get("SPIDER_MAT") else None
if MAT is not None:
    assert len(MAT) in (3, 4), "SPIDER_MAT takes pad, reliability, flicker and, if wanted, miss"
    if len(MAT) == 4:
        MISS = MAT[3]
COLLISION = 1.0
# A blow (task-and-progress.md's judge): the start of a contact (the robot stopped by a wall or an obstacle, not the
# margin's closeness) at HIT_SPEED or faster into it, along the contact's normal (world2d.Discs.impact; body3d.Body's
# in MuJoCo). Contacts less than BLOW_APART seconds apart are one contact and at most one blow: the first of its starts
# at HIT_SPEED or faster, awake (Blows). Each costs BLOW batteries, whatever its speed; a second touching awake costs
# TOUCH times the drain of walking forward at full speed (walking_drain), on top of that drain: energy_of's defaults.
HIT_SPEED = 0.05
BLOW_APART = 1.0
# run's journal (with energy; the addendum, items 19 and 38): a line each JOURNAL s and at each event of a life, to cut
# a life at a time (as the ratchet cuts the best system at the change's earlier death) without its track.
JOURNAL = 10.0
JOURNAL_COLUMNS = ("robot", "time", "event", "measure", "battery", "offspring", "paid", "blows", "touching", "asleep",
                   "alive")
BLOW = 1.0
TOUCH = 2.0
NEAR = 1.0
# The squares (m) of the arena counted by the curiosity hint (run's explore).
CELL = 0.5
INPUTS = 6
TEST_SEEDS = world2d.TEST_SEEDS
AMBIENT = 25.0
ROOM = (20.0, 30.0)
STAND_RISE = 5.0
WALK_RISE = 60.0
HEAT_TAU = 950.0
HOT = 60.0
COOLED = 55.0
HEAT_SECONDS = 900.0
# --heat measured: fitted to the hottest leg servo (rms 0.9 °C) over 10 minutes of walking, 5 of lying and 3 of standing.
RISE = 79.0
FAST_TAU = 39.0
SLOW_TAU = 1120.0
FAST_SHARE = 0.32
# The servos' own limit (read from them); they ran at 82 °C without stopping. COOLED is a guess.
MEASURED_HOT = 85.0
MEASURED_COOLED = 70.0
# Sleep (experiment 64, forage2d.run's sleep): sitting down takes SIT s, getting up WAKE s; the robot cannot walk
# meanwhile nor while asleep. Guesses: the real robot sits and stands in about a second or two.
SIT = 2.0
WAKE = 2.0
# The real robot's camera (--real, issue 32): moving with the body, it misses the tag about one decision in the three
# seconds lying down takes, and while getting up; for now a blink: that chance at every decision then.
REAL_SITTING = 3.0
# SPIDER_LYING="SIT,WAKE,DRAIN": lying down and getting up as the robot's scripts do them (robot/walk_brain.py's
# lie_down 1.7 s, stand_up 1.5 s), each draining DRAIN (standing's 0.63 of treading, the battery session of
# 2026-12-26) for its time, no physics between (no fall); walking waits for the next decision after them.
TRANSITION_DRAIN = None
if os.environ.get("SPIDER_LYING"):
    SIT, WAKE, TRANSITION_DRAIN = (float(x) for x in os.environ["SPIDER_LYING"].split(","))
BLINK = 0.5
# Depleting chargers (run's reserve, issue 35): a charger emptied goes dark (its tag shown no more) until it has
# refilled to REAPPEAR of its reserve; each starts the episode with a random part of it, from STOCKED.
REAPPEAR = 0.5
STOCKED = (0.3, 1.0)


def parameter_count(hidden, inputs=INPUTS):
    return hidden * (inputs + hidden) + 3 * (hidden + 1)


def inputs_of(params, hidden):
    """How many senses a forager of this many parameters has: INPUTS, or one more with the servos' heat."""
    return (len(params) - 3 * (hidden + 1)) // hidden - hidden


def unpack(params, hidden, inputs=INPUTS):
    k = hidden * (inputs + hidden)
    return params[:, :k].reshape(-1, hidden, inputs + hidden), params[:, k:].reshape(-1, 3, hidden + 1)


def hot_and_cooled(heat):
    """Where the servos stop and where they may start again: the guessed heat (True or "guess") or "measured"."""
    return (MEASURED_HOT, MEASURED_COOLED) if heat == "measured" else (HOT, COOLED)


def drain(command):
    """The battery's drain for commands (n x 3 or more: turn, forward, sideways, ...) relative to treading in place."""
    return 1 + np.square(np.asarray(command)[..., :3]) @ DRAIN


def sensed(temperature, heat):
    """The temperature as the brains read it (on the guessed heat's scale, heat_level with heat True): its level up to
    where the servos stop is the same in either heat."""
    return AMBIENT + heat_level(temperature, heat) * (HOT - AMBIENT)


def heat_level(temperature, heat=True):
    """The servos' temperature as the brain sees it: 0 at AMBIENT, 1 where they stop."""
    return (temperature - AMBIENT) / (hot_and_cooled(heat)[0] - AMBIENT)


def world(seeds, foods=FOODS, apart=False, area=None, doors=False):
    """Each seed's arena with its tags: the arena as in world2d (without the obstacles in front of a tag), and the tags'
    positions and the normals of their walls. With apart, no tag is in the camera's sight (in_sight) from another's
    plate (DOCK out), so that turning round at a dark charger finds no other (issue 35): the tags are drawn again until
    so, on different walls if that comes within APART_TRIES draws (not in about a tenth of the arenas, the smallest),
    else on any walls (two or more on one, far enough apart along it). With SPIDER_FLAT set, a flat's instead (see
    spider/flat.py), with area a charger per area m² of its rooms (at least foods; flat.chargers), the tags padded with
    absent ones where flats differ (flat.present). With doors, the flat's doors that swing as well (DOORS; see
    flat.worlds), shut, and a fourth item: which door each post is of (-1: none)."""
    if os.environ.get("SPIDER_FLAT"):
        from spider import flat
        return flat.worlds(os.environ["SPIDER_FLAT"], seeds, foods, in_sight if apart else None, area, doors)
    if area is not None or MATS or doors:
        raise ValueError("a charger per area of rooms (area), mats (SPIDER_MATS) and doors (SPIDER_DOORS) are a "
                         "flat's: set SPIDER_FLAT")
    half, centres, radii = arenas(seeds)
    tags, normals = np.zeros((len(seeds), foods, 2)), np.zeros((len(seeds), foods, 2))
    walls = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], float)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng([seed, 17])

        def draw(sides):
            normal = walls[sides]
            along = rng.uniform(-half[i] + 0.3, half[i] - 0.3, len(sides))
            return -normal * half[i] + along[:, None] * normal[:, ::-1], normal

        tags[i], normals[i] = draw(rng.permutation(4)[:foods])
        if apart:
            rng = np.random.default_rng([seed, 17, 1])
            for k in range(20 * APART_TRIES):
                if not in_sight(tags[i], normals[i]):
                    break
                tags[i], normals[i] = draw(rng.permutation(4)[:foods] if k < APART_TRIES else rng.integers(4, size=foods))
            else:
                raise ValueError(f"no tags out of each other's sight in arena {seed}")
        clear = np.linalg.norm(centres[i][:, None] - tags[i][None], axis=2).min(axis=1) > radii[i] + 2 * RADIUS + 0.3
        radii[i] *= clear
    return (half, centres, radii), tags, normals


APART_TRIES = 500


def in_sight(tags, normals, dock_out=DOCK):
    """Whether any tag is in the camera's sight (within TAG_REACH, at most TAG_SLANT off its face, a mat's from any
    side; the obstacles not counted) from another tag's plate, turning round there."""
    eyes = tags + dock_out * normals
    v = tags[None] - eyes[:, None]
    distance = np.linalg.norm(v, axis=2)
    facing = -np.einsum("jkd,kd->jk", v, normals) / np.maximum(distance, 1e-9)
    seen = (distance < TAG_REACH) & ((facing > math.cos(TAG_SLANT)) | MATS)
    np.fill_diagonal(seen, False)
    return bool(seen.any())


BARRIER_POST = 0.12
BARRIER_GAP = 1.0
BARRIER_CLEAR = 0.6


def barrier(half, tags, normals, clear=0.0, flip=False, gap=BARRIER_GAP):
    """A barrier of touching posts (radius BARRIER_POST) across the arena between two tags, through the middle of the
    way between them and across it, with a gap of gap (m) at its end farther from that middle (with flip, at
    the nearer end: a change evolution never saw): the posts' centres. clear: moved towards the first tag, if need be,
    to stand that far (m) from the start, which is then on the second tag's side."""
    a, b = tags + 2 * RADIUS * normals
    middle, along = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
    middle = middle + min(0.0, -middle @ along - clear) * along
    across = np.array([-along[1], along[0]])
    s = np.arange(-4 * half, 4 * half, BARRIER_POST * 1.25)
    s = s[(np.abs(middle + s[:, None] * across) < half).all(axis=1)]
    if (s.max() < -s.min()) != flip:
        s, across = -s[::-1], -across
    return middle + s[s < s.max() - gap][:, None] * across


def reachable(half, centres, radii, normal):
    """Where along a wall (m from its middle; the wall's normal) a tag can stand with the way to it clear, as world
    keeps it for every tag."""
    side = np.array([normal[1], normal[0]])
    alongs = np.linspace(-half + 0.3, half - 0.3, 41)
    at = -normal * half + alongs[:, None] * side
    clear = np.linalg.norm(centres[None] - at[:, None], axis=2) > radii + 2 * RADIUS + 0.3
    return alongs[(clear | (radii == 0)).all(axis=1)]


# How long the roaming food stays in one place (s, from and to).
ROAM = (120.0, 240.0)


def changes(seed, foods=FOODS, harder=False):
    """The changes to the seed's world for a changing world (see run's changing): (remove, block, move) as run's, or
    None. A quarter of the episodes each: no change; two tags taken away midway; that and then a barrier between the
    two left; the two tags and the barrier there from the start (half of these without the tag on the robot's side).
    harder: a fifth each, the barrier's gap on either side at random (see barrier's flip), and the fifth kind: midway
    every tag moves along its wall, at least a metre where it can, to where the way to it is clear (if
    there is no such place, it stays). harder "alone": every episode the third kind with one tag left, by the barrier
    (experiment 4's world in training: a search or nothing)."""
    if foods < 3:
        return None, None, None
    rng = np.random.default_rng([seed, 41])
    kind = 3 if harder == "alone" else rng.integers(5 if harder else 4)
    tags = rng.permutation(foods)
    pair, others = [int(t) for t in tags[:2]], [int(t) for t in tags[2:]]
    flip = (bool(rng.random() < 0.5),) if harder else ()
    if kind == 0:
        return None, None, None
    if kind == 1:
        return (float(rng.uniform(100, 500)), others), None, None
    if kind == 2:
        time = float(rng.uniform(100, 400))
        return (time, others), (time + float(rng.uniform(30, 200)), pair) + flip, None
    if kind == 3:
        alone = harder == "alone" or rng.random() < 0.5
        return (0.0, others + pair[1:] * int(alone)), (0.0, pair) + flip, None
    (half, centres, radii), where, normals = world([seed], foods)
    alongs = []
    for k in range(foods):
        options = reachable(half[0], centres[0], radii[0], normals[0, k])
        was = where[0, k] @ np.array([normals[0, k, 1], normals[0, k, 0]])
        far = options[np.abs(options - was) >= 1.0]
        # Where no place on its wall is clear, it stays.
        alongs.append(float(rng.choice(far if len(far) else options)) if len(options) else float(was))
    return None, None, (float(rng.uniform(100, 500)), list(range(foods)), alongs)


def roams(seed, foods=FOODS):
    """A world where the food roams (see run's changing "roam"): one tag at a time, which every ROAM seconds or so goes
    and another, on another wall, appears: (remove, restore), each a list of (time, tags) as run's."""
    rng = np.random.default_rng([seed, 43])
    order = [int(t) for t in rng.permutation(foods)]
    remove, restore, time, k = [(0.0, order[1:])], [], 0.0, 0
    while True:
        time += float(rng.uniform(*ROAM))
        if time >= HEAT_SECONDS:
            return remove, restore
        other = order[(k + 1 + int(rng.integers(foods - 1))) % foods]
        remove.append((time, [order[k % foods]]))
        restore.append((time, [other]))
        k = order.index(other)


def roaming(seed, share=0.5):
    """In the "mixed" world (see run's changing), whether this seed's episode has the roaming food (share of them: half
    unless evolution ramps it up) or the one tag by a barrier (changes' "alone"). A seed that roams at one share roams
    at every larger one."""
    return bool(np.random.default_rng([seed, 47]).random() < share)


def in_mat_sight(bearing, distance):
    """Whether the tagless world's camera sees a mat at bearing (off the camera's axis, radians) and distance (m) from
    its eye: in the field, MAT_NEAR or more ahead along the axis, within REACH (camera's MATS)."""
    return abs(bearing) < FIELD and distance * math.cos(bearing) >= MAT_NEAR and distance < REACH


def camera(discs, tags, normals, gone, rng, pan=None):
    """The nearest tag each disc's camera sees: whether, its bearing (radians, off the body's heading) and distance
    (m), and which (-1 none). pan: the camera's turn off the body's heading (radians, one a disc; None: none)."""
    heading = np.asarray(discs.heading, float) if pan is None else np.asarray(discs.heading, float) + pan
    if MATS:
        eye = discs.pos + CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], -1)
        v = tags - eye[:, None]
        ahead = v[..., 0] * np.cos(heading)[:, None] + v[..., 1] * np.sin(heading)[:, None]
        gone = gone | (ahead < MAT_NEAR)
        normals = np.zeros_like(normals)  # facing 0: seen from any side
    if world2d.fast2d is not None:
        chance = rng.random(gone.shape)
        seen, bearing, distance, which = world2d.fast2d.camera(
            discs.pos, heading, discs.centres, discs.radii, tags, normals, gone, chance, CAMERA_X, FIELD, REACH, SLANT,
            MISS, *world2d.grid_of(discs))
        return seen, bearing if pan is None else bearing + pan, distance, which
    n = len(discs.pos)
    forward = np.stack([np.cos(heading), np.sin(heading)], -1)
    eye = discs.pos + CAMERA_X * forward
    v = tags - eye[:, None]
    distance = np.linalg.norm(v, axis=2)
    bearing = (np.arctan2(v[..., 1], v[..., 0]) - heading[:, None] + math.pi) % (2 * math.pi) - math.pi
    facing = -np.einsum("nfk,nfk->nf", v, normals) / np.maximum(distance, 1e-9)
    seen = (np.abs(bearing) < FIELD) & (distance < REACH) & (facing > math.cos(SLANT)) & ~gone
    seen &= rng.random(seen.shape) > MISS
    # Hidden behind an obstacle: the line of sight passes through its circle.
    o = discs.centres[:, None, :, :] - eye[:, None, None, :]
    t = np.clip(np.einsum("nok,nfk->nfo", discs.centres - eye[:, None], v) / np.maximum(distance ** 2, 1e-9)[..., None],
                0, 1)
    closest = eye[:, None, None, :] + t[..., None] * v[:, :, None, :]
    blocked = ((np.linalg.norm(closest - discs.centres[:, None], axis=3) < discs.radii[:, None]) &
               (discs.radii[:, None] > 0)).any(axis=2)
    del o
    seen &= ~blocked
    nearest = np.where(seen, distance, np.inf).argmin(axis=1)
    rows = np.arange(n)
    which = np.where(seen[rows, nearest], nearest, -1)
    bearing = bearing[rows, nearest]
    return which >= 0, bearing if pan is None else bearing + pan, distance[rows, nearest], which


def told_sight(sight, rng):
    """A camera's sight (seen, bearing, distance, which) as the brain is told it: with MAT_NOISE the bearing and the
    distance off by its errors (rng draws for every robot, seen or not, so the draws do not depend on the sight)."""
    if MAT_NOISE is None:
        return sight
    seen, bearing, distance, which = sight
    e = rng.normal(size=(2, len(seen)))
    return (seen, bearing + math.radians(MAT_NOISE[0]) * e[0] * seen,
            np.maximum(distance * (1.0 + MAT_NOISE[1] * e[1] * seen), 0.0), which)


def sight_normal(discs, tags, normals, which, pan=None, bearing=None):
    """The normal the brain is told of the tag seen (which; any for none): its wall's, or a mat's (MATS) the line of
    sight from the mat to the camera as it looked (pan: its turn off the heading). With SENSORS_ONLY a mat's is the
    line of the bearing told (bearing: off the body's heading, pan in it), its one noisy measurement, and none seen
    gives 0."""
    rows = np.arange(len(which))
    if SENSORS_ONLY:
        if MATS:
            angle = np.asarray(discs.heading, float) + bearing
            v = -np.stack([np.cos(angle), np.sin(angle)], -1)
        else:
            v = normals[rows, np.maximum(which, 0)]
        return v * (which >= 0)[:, None]
    if not MATS:
        return normals[rows, np.maximum(which, 0)]
    heading = np.asarray(discs.heading, float) + (0.0 if pan is None else pan)
    eye = discs.pos + CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], -1)
    v = eye - tags[rows, np.maximum(which, 0)]
    return v / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]


def turned(v, angle):
    """Vectors v (n x 2) turned by angle (n): a normal the camera sees, told in the frame of a heading off by angle."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], -1)


class ForagerBrain:
    """One forager, step by step as on the robot: each decision, the senses in, the commands out."""

    def __init__(self, params, hidden):
        params = np.asarray(params, float)
        self.inputs = inputs_of(params, hidden)
        self.w_in, self.w_out = (w[0] for w in unpack(params[None], hidden, self.inputs))
        self.h = np.zeros(hidden)

    def __call__(self, reading, battery, seen, bearing, distance, temperature=AMBIENT):
        senses = [1.0, reading / SONAR_MAX, battery, float(seen), bearing / FIELD if seen else 0.0,
                  distance / REACH if seen else 0.0] + [heat_level(temperature)] * (self.inputs - INPUTS)
        x = np.concatenate([senses, self.h])
        self.h = np.tanh(self.w_in @ x)
        return np.tanh(self.w_out @ np.concatenate([[1.0], self.h]))


def from_wanderer(brain, hidden, inputs=INPUTS):
    """A forager with this many senses that starts as a saved brain: a forager, or the flat world's wanderer
    (spider/world2d.py), whose battery, camera (and heat) inputs start at zero, so it walks and keeps off the walls. With
    more hidden units or senses than it has, the new ones start with zero weights: the brain does exactly what it did."""
    z = np.load(brain)
    old = int(z["hidden"])
    assert old <= hidden, f"{brain} has {old} hidden units, more than {hidden}"
    if len(z["params"]) in (parameter_count(old), parameter_count(old, INPUTS + 1)):
        senses = inputs_of(z["params"], old)
        w_in, w_out = unpack(z["params"][None], old, senses)
    else:
        w_in, w_out = world2d.unpack(z["params"][None], old)
        senses = 2
    assert senses <= inputs, f"{brain} has {senses} senses, more than {inputs}"
    ours, out = np.zeros((hidden, inputs + hidden)), np.zeros((3, hidden + 1))
    ours[:old, :senses] = w_in[0, :, :senses]
    ours[:old, inputs:inputs + old] = w_in[0, :, senses:]
    out[:, :old + 1] = w_out[0]
    return np.concatenate([ours.ravel(), out.ravel()])


# The camera as a range finder (experiment 77: what knowing the walls in sight would be worth, before measuring whether
# the real camera can tell them, e.g. by where the floor meets the wall): WALL_RAYS rays across its FIELD, each the
# distance to the nearest wall or obstacle up to WALL_REACH (m; beyond: WALL_REACH, nothing), off by WALL_NOISE of it.
WALL_RAYS = 7
WALL_ANGLES = np.linspace(-FIELD, FIELD, WALL_RAYS)
WALL_REACH = TAG_REACH
WALL_NOISE = 0.05
# SPIDER_WALL_SECTOR=S: each ray reads the nearest wall or obstacle anywhere in its sector (its share of the FIELD, out
# to halfway to its neighbours), found by S sub-rays across it, instead of along its middle line alone: a chair's leg
# between two rays no longer goes unseen (the real robot walked into them, exp262; exp263). The real camera reads the
# same (robot/eyes_video.rays): the nearest thing in the sector at least a sub-ray's spacing wide. Unset or 1: the
# middle line alone.
WALL_SECTOR = int(os.environ.get("SPIDER_WALL_SECTOR") or 1)
# The real camera cannot see the floor near the robot (robot session of 2026-12-13, the arm at 550:91:450 standing):
# below the frame it ends WALL_NEAR_SIDE m ahead, and behind the claws, which hide the middle WALL_CLAWS either side,
# WALL_NEAR_CLAWS m. A wall nearer than that shows no floor before it: the camera only tells it is that near or nearer.
WALL_NEAR_SIDE = 0.43
WALL_NEAR_CLAWS = 0.63
WALL_CLAWS = math.radians(13.4)
WALL_NEAR = np.array([WALL_NEAR_CLAWS if abs(a) < WALL_CLAWS else WALL_NEAR_SIDE / math.cos(a)
                      for a in np.linspace(-FIELD, FIELD, WALL_RAYS)])


def wall_bound(walls, near):
    """Which rays say only "this near or nearer": with near (camera_near), those at the near limit."""
    return walls <= WALL_NEAR + 1e-9 if near and walls.shape[-1] == WALL_RAYS else np.zeros(walls.shape, bool)


# The camera's errors as measured (camera_measured; robot session of 2026-12-19, SegFormer's floor, robot/floor_seg.py;
# wiki Robot-sessions): its middle ray against the sonar in the 7 films with truth below 1.5 m reads MEASURED_BIAS far
# on average, each film off by MEASURED_PLACE more or less (a radiator read 28 % near, a wall at 30° 22 % far) and each
# frame by MEASURED_FRAME about its film's error. As the films' errors stay while the view does, a ray's error stays
# with the place it meets: a field over the floor, standard normal values every MEASURED_CELL m (a guess: the films do
# not tell how far a look's error reaches), drawn for each arena. Beyond MEASURED_SURE the camera often misses a wall
# (reads none): of the two walls filmed from there, the dark one in 62-99 % of the frames, the lit one in 8 %; a place
# is missed from there for MEASURED_MISS of the field's places (a second field), at every look.
MEASURED_BIAS = 0.027
MEASURED_PLACE = 0.174
MEASURED_FRAME = 0.033
MEASURED_CELL = 0.5
MEASURED_SURE = 1.5
MEASURED_MISS = 0.5


class CameraErrors:
    """camera_measured's fields for the robots of a run (each seed's, the same for its brains: robot r is seed r % s's):
    the error's and the misses' (see MEASURED_BIAS), standard normal on a grid MEASURED_CELL wide over the arenas."""

    def __init__(self, seeds, half):
        self.extent = float(np.max(np.abs(half))) + MEASURED_CELL
        cells = int(np.ceil(2 * self.extent / MEASURED_CELL)) + 2
        drawn = np.stack([np.random.default_rng([seed, 71]).normal(size=(2, cells, cells)) for seed in seeds])
        self.error, self.miss = drawn[:, 0], drawn[:, 1]
        self.miss_below = statistics.NormalDist().inv_cdf(MEASURED_MISS)

    def at(self, field, points):
        """The field at points (robots x 2, m), bilinear between its values, scaled back to a standard normal."""
        u = (points + self.extent) / MEASURED_CELL
        i = np.clip(np.floor(u).astype(int), 0, field.shape[1] - 2)
        f = np.clip(u - i, 0.0, 1.0)
        s = np.arange(len(points)) % len(field)
        w = [(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]]
        v = (w[0] * field[s, i[:, 0], i[:, 1]] + w[1] * field[s, i[:, 0] + 1, i[:, 1]]
             + w[2] * field[s, i[:, 0], i[:, 1] + 1] + w[3] * field[s, i[:, 0] + 1, i[:, 1] + 1])
        return v / np.sqrt(sum(x * x for x in w))

    def read(self, true, points, rng):
        """What the camera reads (m; WALL_REACH: none) for walls true m away at points."""
        error = (MEASURED_BIAS + MEASURED_PLACE * self.at(self.error, points)
                 + MEASURED_FRAME * rng.normal(size=len(true)))
        missed = (true >= MEASURED_SURE) & (self.at(self.miss, points) < self.miss_below)
        return np.where((true < WALL_REACH) & ~missed, true * (1 + error), WALL_REACH)


def sub_angles(sector=WALL_SECTOR):
    """The sub-rays' angles off the heading (rays x sector): sector of them across each ray's share of the FIELD,
    each in the middle of its own part."""
    step = 2 * FIELD / (WALL_RAYS - 1)
    return WALL_ANGLES[:, None] + ((np.arange(sector) + 0.5) / sector - 0.5) * step


def wall_ranges(discs, rng, near=False, measured=None, pan=None, sector=None):
    """How far the walls and obstacles are along the camera's WALL_RAYS rays (robots x rays, m; WALL_REACH: none);
    with near, no nearer than WALL_NEAR (see wall_bound); with measured (a CameraErrors), off as the real camera's
    measured errors (see MEASURED_BIAS), else by WALL_NOISE. pan: the camera's turn off the body's heading (radians,
    one a robot; None: none). sector (default WALL_SECTOR): above 1, each ray the nearest of its sector's sub-rays
    (sub_angles), the error then drawn once for the ray at that hit."""
    sector = WALL_SECTOR if sector is None else sector
    n = len(discs.pos)
    heading = np.asarray(discs.heading, float) if pan is None else np.asarray(discs.heading, float) + pan
    if sector > 1:
        angles = sub_angles(sector)
        if world2d.fast2d is not None:
            flat_angles = angles.ravel()
            none = np.zeros((0, 0, 0))
            true = world2d.fast2d.walls(discs.pos, heading, discs.half, discs.centres, discs.radii, flat_angles,
                                        np.zeros((len(flat_angles), n)), 0.0, WALL_REACH, np.zeros((0, 0)),
                                        np.zeros((0, 0)), none, none, 0.0, MEASURED_CELL, 0.0, 0.0, 0.0, 0.0, 0.0,
                                        *world2d.grid_of(discs)).reshape(n, WALL_RAYS, sector)
        else:
            true = np.stack([np.stack([world2d.nearest_hit(discs.pos, heading + a, discs.half, discs.centres,
                                                           discs.radii, np.zeros(n)) for a in row], 1)
                             for row in angles], 1)
        which = true.argmin(axis=2)
        best = np.take_along_axis(true, which[..., None], 2)[..., 0]
        along = angles[np.arange(WALL_RAYS)[None], which]
        out = np.empty((n, WALL_RAYS))
        for k in range(WALL_RAYS):
            if measured is None:
                out[:, k] = np.where(best[:, k] < WALL_REACH, best[:, k] * (1 + WALL_NOISE * rng.normal(size=n)),
                                     WALL_REACH)
            else:
                a = heading + along[:, k]
                hit = discs.pos + np.minimum(best[:, k], WALL_REACH)[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
                out[:, k] = measured.read(best[:, k], hit, rng)
        out = np.clip(out, 0.02, WALL_REACH)
        return np.maximum(out, WALL_NEAR) if near else out
    if world2d.fast2d is not None:
        # The normal numbers ray by ray as the loop below draws them (a Generator's draws do not depend on the batch).
        z = rng.normal(size=(WALL_RAYS, n))
        if measured is None:
            cos = sin = np.zeros((0, 0))
            error = miss = np.zeros((0, 0, 0))
            extent = miss_below = 0.0
        else:
            cos = np.array([np.cos(heading + a) for a in WALL_ANGLES])
            sin = np.array([np.sin(heading + a) for a in WALL_ANGLES])
            error, miss, extent, miss_below = measured.error, measured.miss, measured.extent, measured.miss_below
        out = world2d.fast2d.walls(discs.pos, heading, discs.half, discs.centres, discs.radii, WALL_ANGLES, z,
                                   WALL_NOISE, WALL_REACH, cos, sin, error, miss, extent, MEASURED_CELL, MEASURED_BIAS,
                                   MEASURED_PLACE, MEASURED_FRAME, MEASURED_SURE, miss_below, *world2d.grid_of(discs))
        out = np.clip(out, 0.02, WALL_REACH)
        return np.maximum(out, WALL_NEAR) if near else out
    out = np.empty((n, WALL_RAYS))
    for k, a in enumerate(WALL_ANGLES):
        best = world2d.nearest_hit(discs.pos, heading + a, discs.half, discs.centres, discs.radii, np.zeros(n))
        if measured is None:
            out[:, k] = np.where(best < WALL_REACH, best * (1 + WALL_NOISE * rng.normal(size=n)), WALL_REACH)
        else:
            hit = discs.pos + np.minimum(best, WALL_REACH)[:, None] * np.stack([np.cos(heading + a),
                                                                               np.sin(heading + a)], 1)
            out[:, k] = measured.read(best, hit, rng)
    out = np.clip(out, 0.02, WALL_REACH)
    return np.maximum(out, WALL_NEAR) if near else out

# How much of the flat a robot looks at (score's stats, not the fitness): its floor in cells SIGHT_CELL wide, a cell
# seen once the camera's view (SIGHT_RAYS rays across its FIELD, up to TAG_REACH, stopped by walls and obstacles) has
# passed over it. "seen": the share of the floor seen at least once; "fresh": the share seen within the last FRESH s,
# averaged over the time alive (a rat that keeps going round its home scores high; one that looked once and parks, low).
SIGHT_CELL = 0.25
SIGHT_RAYS = 15
FRESH = 600.0


class Sight:
    """The stats "seen" and "fresh" (see SIGHT_CELL) for every robot of a run. Its floor: the cells the robot's centre
    can get to from where it starts (clear of everything by its RADIUS, joined side to side)."""

    def __init__(self, discs):
        from scipy import ndimage
        n = len(discs.pos)
        self.edge = float(np.max(discs.half))
        self.cells = int(np.ceil(2 * self.edge / SIGHT_CELL))
        centre = (np.arange(self.cells) + 0.5) * SIGHT_CELL - self.edge
        x, y = np.meshgrid(centre, centre, indexing="ij")
        self.floor = np.zeros((n, self.cells * self.cells), bool)
        arenas = {}
        for r in range(n):
            start = tuple(np.clip(((discs.pos[r] + self.edge) / SIGHT_CELL).astype(int), 0, self.cells - 1))
            key = (float(discs.half[r]), discs.centres[r].tobytes(), discs.radii[r].tobytes(), start)
            if key not in arenas:
                room = float(discs.half[r]) - RADIUS
                clear = (np.abs(x) < room) & (np.abs(y) < room)
                for c, radius in zip(discs.centres[r], discs.radii[r]):
                    if radius > 0:
                        clear &= np.hypot(x - c[0], y - c[1]) > radius + RADIUS
                parts, _ = ndimage.label(clear)
                # Pressed against something at the start: the part of the nearest clear cell.
                i, j = np.argwhere(clear)[np.argmin(np.hypot(*(np.argwhere(clear) - start).T))] if clear.any() else start
                arenas[key] = (parts == parts[i, j]).ravel() if parts[i, j] else clear.ravel()
            self.floor[r] = arenas[key]
        self.last = np.full((n, self.cells * self.cells), -np.inf)
        self.fresh = np.zeros(n)
        self.time = np.zeros(n)

    def look(self, discs, now, alive, pan=None):
        heading = np.asarray(discs.heading, float) if pan is None else np.asarray(discs.heading, float) + pan
        if world2d.fast2d is not None:
            world2d.fast2d.look(discs.pos, heading, np.asarray(discs.half, float), discs.centres, discs.radii,
                                np.asarray(alive), self.floor, self.last, float(now), FIELD, SIGHT_RAYS, TAG_REACH,
                                SIGHT_CELL, self.edge, FRESH, self.fresh, self.time, *world2d.grid_of(discs))
            return
        n = len(discs.pos)
        rows = np.arange(n)
        for a in np.linspace(-FIELD, FIELD, SIGHT_RAYS):
            reach = np.minimum(world2d.nearest_hit(discs.pos - world2d.SONAR_X * np.stack(
                [np.cos(heading + a), np.sin(heading + a)], -1), heading + a, discs.half, discs.centres, discs.radii,
                np.zeros(n)), TAG_REACH)
            for d in np.arange(0.0, TAG_REACH, SIGHT_CELL / 2):
                at = discs.pos + d * np.stack([np.cos(heading + a), np.sin(heading + a)], -1)
                ij = ((at + self.edge) / SIGHT_CELL).astype(int)
                ok = alive & (d < reach) & (ij >= 0).all(1) & (ij < self.cells).all(1)
                self.last[rows[ok], ij[ok, 0] * self.cells + ij[ok, 1]] = now
        floor = np.maximum(self.floor.sum(1), 1)
        self.fresh += alive * ((now - self.last < FRESH) & self.floor).sum(1) / floor
        self.time += alive

    def stats(self):
        floor = np.maximum(self.floor.sum(1), 1)
        return (np.isfinite(self.last) & self.floor).sum(1) / floor, self.fresh / np.maximum(self.time, 1)


class Doors:
    """The doors of every robot's flat opening and shutting (DOORS): each robot's own, as its arena's draw says but for
    the shutting it waits out. Their posts stand in discs at their radii shut (discs.most) and 0 open; they start open,
    those drawn shut shutting at the first step (if the robot is clear of them). switches: how many times each robot's
    doors have opened or shut."""

    def __init__(self, seeds, b, door, discs):
        mean, share = DOORS
        self.means = (2 * mean * (1 - share), 2 * mean * share)
        self.seeds, self.door = list(seeds), door
        s, count = len(seeds), int(door.max()) + 1
        self.posts = [[np.flatnonzero(door[i] == d) for d in range(count)] for i in range(s)]
        self.rngs = [[np.random.default_rng([seed, 103, d]) for d in range(count)] for seed in seeds]
        first = np.array([[r.random() < share for r in row] for row in self.rngs], bool).reshape(s, count)
        # Each door's spells, open and shut by turns from its first, drawn as the robots reach them.
        self.spells = [[[] for _ in range(count)] for _ in range(s)]
        self.first = first
        n = b * s
        self.shut = np.zeros((n, count), bool)
        self.spell = np.zeros((n, count), int)
        self.next = np.full((n, count), np.inf)
        self.switches = np.zeros(n)
        for r in range(n):
            for d in range(count):
                if len(self.posts[r % s][d]):
                    self.next[r, d] = 0.0 if first[r % s, d] else self.length(r % s, d, 0)
                    self.spell[r, d] = 0 if first[r % s, d] else 1
        discs.most = np.where(door >= 0, discs.radii, 0.0)
        discs.swap(np.where(door >= 0, 0.0, discs.radii))

    def length(self, i, d, k):
        """How long arena i's door d's spell k lasts (s)."""
        spells = self.spells[i][d]
        while len(spells) <= k:
            shut = int((len(spells) % 2 == 0) == self.first[i, d])
            spells.append(self.rngs[i][d].exponential(self.means[shut]))
        return spells[k]

    def step(self, discs, now, margin=0.0):
        """The doors due at now (s) switched in discs, but for those that would shut on the robot."""
        due = self.next <= now
        if not due.any():
            return
        s, changed = len(self.seeds), False
        for r, d in zip(*np.nonzero(due)):
            i = r % s
            if not self.shut[r, d]:
                k = self.posts[i][d]
                gap = np.linalg.norm(discs.centres[r, k] - discs.pos[r], axis=1) - discs.most[r, k]
                if gap.min() < RADIUS + margin:
                    continue
            self.shut[r, d] = not self.shut[r, d]
            self.next[r, d] = now + self.length(i, d, self.spell[r, d])
            self.spell[r, d] += 1
            self.switches[r] += 1
            changed = True
        if changed:
            shut = np.take_along_axis(self.shut, np.maximum(self.door, 0), 1)
            discs.swap(np.where(self.door >= 0, discs.most * shut, discs.radii))


def gross_charge(net, life):
    """The seconds a mat takes to give a battery's worth when lying on it fills an empty battery in net seconds: it
    also feeds lying's drain (the Pi, the board and the servos' electronics)."""
    return 1.0 / (1.0 / net + LYING_DRAIN / life)


def on_mat(pos, docks, out, pad):
    """The distances (n x mats) from each robot's centre, its belly, to each mat's centre (inf where out: dark or
    gone) and whether it lies on one: within pad (m), the judge's one tolerance (task-and-progress.md: 15 cm)."""
    d = np.where(out, np.inf, np.linalg.norm(pos[:, None] - docks, axis=2))
    return d, d.min(axis=1) < pad


def walking_drain(life):
    """The battery's drain a second walking forward at full speed (batteries; DRAIN, so SPIDER_BATTERY's too)."""
    return float(drain(np.array([0.0, 1.0, 0.0]))) / life


def fitness_of(lived, contact, blows, meals, close, visited, collision, hit, meal, near, explore):
    """run's fitness from its totals so far: minutes lived (awake, with sleep) less the touching (collision a second)
    and the blows (hit each), plus the hints."""
    return (lived / 60 - collision * contact - hit * blows + meal * meals + near * close / 60
            + (explore * visited.sum(axis=1) if explore else 0.0))


def write_journal(journal, path):
    """forage2d.run's journal (one robot's) to a gzipped TSV."""
    import gzip
    with gzip.open(path, "wt") as f:
        f.write("\t".join(JOURNAL_COLUMNS[1:]) + "\n")
        for line in journal:
            f.write("\t".join(f"{v:.6g}" if isinstance(v, float) else str(int(v) if isinstance(v, bool) else v)
                              for v in line[1:]) + "\n")


def read_journal(path):
    """write_journal's lines as dicts of floats (event a string)."""
    import csv
    import gzip
    with gzip.open(path, "rt") as f:
        return [{k: (v if k == "event" else float(v)) for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def energy_of(offspring, battery, start, contact, blows, collision, hit, life):
    """run's fitness with energy, from its totals so far: the batteries' worth of energy gained (what went to the
    offspring, plus the battery's gain) less the touching, collision times walking_drain a second, and the blows, hit
    batteries each (the judge's: TOUCH and BLOW; in MuJoCo blows is the starts' price, Contacts)."""
    return offspring + np.maximum(battery, 0.0) - start - collision * walking_drain(life) * contact - hit * blows


class Blows:
    """The blows of n robots, step by step (see BLOW_APART): step takes each one's impact (world2d.Discs.impact: -1
    out of contact) and whether it is awake, and returns which struck a blow this step."""

    def __init__(self, n):
        self.apart = round(BLOW_APART / DT)
        self.free = np.full(n, self.apart)
        self.blown = np.zeros(n, bool)

    def step(self, impact, awake):
        contact = np.asarray(impact) >= 0
        start = contact & (self.free > 0)
        self.blown &= ~(start & (self.free >= self.apart))
        blow = start & awake & (np.asarray(impact) >= HIT_SPEED) & ~self.blown
        self.blown |= blow
        self.free = np.where(contact, 0, self.free + 1)
        return blow


class Contacts:
    """The judge's touches of one robot, physics step by physics step (task-and-progress.md, 55b4fac). step takes the
    pairs touching this step, {(part, obstacle): speed}, the speed the normal part of their relative velocity into
    the obstacle just before the step (m/s), the step's time in the life and its length (s) and whether the robot is
    awake; it returns what the
    step costs: the starts' price (batteries), the blows and the seconds touching awake.

    A pair not touching the step before starts touching: that costs min(v / HIT_SPEED, 1), less the largest earlier
    start on the same obstacle, each fading linearly to 0 over BLOW_APART from its own start (so a blow costs 1
    whatever its speed). A start at HIT_SPEED or faster is a blow if BLOW_APART has passed since the last blow on that
    obstacle (weak touches do not extend the window). Different obstacles count apart; starts in one step go in the
    order of their pairs. struck counts the blows by obstacle (a report's causes)."""

    def __init__(self):
        self.active = set()
        self.starts = {}
        self.blown = {}
        self.struck = collections.Counter()

    def step(self, touching, t, dt, awake=True):
        paid, blows = 0.0, 0
        for pair in sorted(set(touching) - self.active):
            obstacle, v = pair[1], max(float(touching[pair]), 0.0)
            if not awake:
                continue
            price = min(v / HIT_SPEED, 1.0)
            kept = [(s, p) for s, p in self.starts.get(obstacle, []) if t - s < BLOW_APART - 1e-9]
            memory = max((p * (1 - (t - s) / BLOW_APART) for s, p in kept), default=0.0)
            paid += max(0.0, price - memory)
            self.starts[obstacle] = kept + [(t, price)]
            if v >= HIT_SPEED and t - self.blown.get(obstacle, -math.inf) >= BLOW_APART - 1e-9:
                self.blown[obstacle] = t
                self.struck[obstacle] += 1
                blows += 1
        self.active = set(touching)
        return paid, blows, dt if touching and awake else 0.0


def blow_steps(impact, awake):
    """The steps of one robot's blows as Blows strikes them, from its impact and whether it was awake, step by step."""
    impact, awake = np.asarray(impact, float), np.asarray(awake, bool)
    apart = round(BLOW_APART / DT)
    last, blown, out = -apart - 1, False, []
    for k in np.flatnonzero(impact >= 0):
        free = k - last - 1
        if free >= apart:
            blown = False
        if free > 0 and awake[k] and impact[k] >= HIT_SPEED and not blown:
            out.append(k)
            blown = True
        last = k
    return np.array(out, int)


def chargers_eaten(track):
    """From run's record: how many different chargers each robot ate from (each meal at the tag nearest to where it
    began). Above 1 only if it went on to another charger: a charger relighting under it is another meal there."""
    robot, step = np.nonzero(track["ate"])
    tags = track["tags"]
    nearest = np.linalg.norm(tags[robot, step] - track["pos"][robot, step][:, None], axis=-1).argmin(axis=1)
    used = np.zeros((tags.shape[0], tags.shape[2]), bool)
    used[robot, nearest] = True
    return used.sum(axis=1)


def run(params, hidden, seeds, record=False, robust=False, meal=0.0, near=0.0, explore=0.0, regrow=REGROW,
        margin=0.0, foods=FOODS, heat=False, seconds=None, life=LIFE, agent=None, remove=None,
        block=None, changing=False, restore=None, move=None, grow=1.0, gap=BARRIER_GAP,
        collision=None, stats=None, share=0.5, standoff=0.0, pad=None, still=1.0, charge=EAT, dock_out=DOCK,
        camera_lag=0.0, plate_clear=0.0, hit=None, sleep=False, delay=SIT, wake=WAKE, reliability=1.0, real=False,
        reserve=None, refill=(600.0, 1200.0), body=None, apart=False, camera_walls=False,
        camera_near=False, sight=False, energy=False, known=0.0, keep=None, camera_measured=False, area=None,
        touch_awake=False, start_charge=(0.6, 1.0), net_charge=False, journal=None):
    """Every brain (rows of params) in every seed's episode: their fitness, brains x seeds; with record, also the
    episodes step by step (record "light": without the posts, which a flat's thousand make tens of GB; keep, a slice:
    only those robots' episodes, as spider.planner2d's film, which runs score's batch to film one of it). regrow: how long a tag eaten is gone (s); margin: closer than that to anything (m) counts
    as touching it; foods: how many tags (in the square arena on different walls, at most 4; in a flat any, a slot each
    in the planners' memory up to planner2d.TAG_LIMIT); heat: the servos warm up and can overheat
    (True or "guess": the guessed heat, "measured": the robot's; the episodes then last HEAT_SECONDS unless seconds
    says otherwise); life: how long the battery lasts standing (s); remove: (time, tags): those tags are taken
    away for good at that time (s); block: (time, tags), a barrier (see barrier) goes up at that time between
    those two tags (if at the start, clear of the robot: BARRIER_CLEAR); remove and block may also be lists, one for
    each seed (None: no change); changing: each seed's own changes (see changes) instead ("harder": changes'
    harder ones; "roam": one tag at a time, moving every few minutes to another wall, see roams, with remove and restore
    then lists of (time, tags) for each seed; "mixed": half the episodes "roam", half "alone", see roaming; share: the part that roams, if not half). For the held-out test
    (spider/heldout.py), changes evolution never saw: block may have a third item, flip (see barrier); restore: (time,
    tags), tags taken away come back then; move: (time, tag, along), the tag moves along its wall to along (m from the
    wall's middle) then (tag and along may be lists); restore and move may also be lists, one for each seed; grow: every arena that many times
    larger; gap: the barriers' gap (m, see barrier); collision: the fitness lost for every second touching (minutes;
    with energy, times walking_drain: batteries; default COLLISION, with energy TOUCH, the judge's); stats, a
    dict if given, gets each episode's meals ("meals"), seconds touching ("contact", brains x seeds; asleep too) and those of them up and
    awake ("contact_awake": lying, its servos released, it rubs nothing; the world audit); standoff: the food out in the
    room, every tag on a thin post (not an obstacle) that far (m) from its wall, still facing the room, so the robot
    can eat without coming near the wall; pad: the food a dock instead (a charging plate on the floor in front of each
    tag, its centre dock_out m out, pad m in radius, which never runs out): the robot charges while its centre is on the
    plate and it moves less than still (of any command, 0 to 1), filling from empty in charge seconds.
    plate_clear: with pad, the barriers' posts nearer than that (m) to any plate's centre left out (a plate the robot
    cannot stand on without touching a post otherwise; experiment 50). hit: the fitness lost for a blow (see
    HIT_SPEED, Blows), whatever its speed (minutes; with energy, batteries; default none, with energy BLOW, the
    judge's); stats gets their number, "blows" (and "hits", the same: once their weight).
    sleep (with pad and an agent): the only way to charge is to sleep (experiment 64). The agent's fourth command above 0
    asks to sleep, at or below 0 to wake; it sits down, cannot walk while asleep and takes wake s to get up again. It
    charges asleep, from delay s after it lay down, if its centre is within pad of a plate (pad inf: anywhere) and
    this sleep's charging works (a chance of reliability each time it lies down); the agent senses "asleep" (also
    while getting up) and "charging". The fitness counts only the time awake (a robot asleep earns nothing; but see
    energy), and stats gets "awake", "asleep" (s) and "sleeps".
    camera_lag: the brain sees the camera's view of that many seconds ago (the real camera's is 0.05-0.2 s, longer in
    the dark; a fraction of a step DT is a chance of the older view), while eating and docking go by the present one.
    real: the real robot's walk and sonar (world2d.REAL_GAINS) and, with sleep, its camera blinking while it lies
    down and gets up (BLINK).
    reserve (with sleep): every charger holds that many full batteries at most (issue 35, patch foraging); charging
    takes from the nearest one, which refills from empty to full in its own time, drawn for the episode from refill
    (s, from and to). Emptied, it goes dark until it has refilled to REAPPEAR of its reserve (stats gets "darks", how
    many times one went dark): one charger alone cannot keep a robot awake for long, several can. stats also gets
    "wasted", the refill lost while chargers were full, "wasted_before", the part of it lost at chargers the robot had
    not charged at yet, and "left", what they hold at the end (batteries): what they held at the start and their refill
    is what was taken, wasted and left, so with energy, fitness + left counts a charge alike whether the robot has
    taken it by the end or it still waits in its charger. A robot that dies leaves its chargers refilling until the
    end, so stats also gets "stocked", what they held at the start, and "left_life", what they held as its life ended
    (at its death, or the end): fitness + left_life - stocked is the energy with the chargers' store kept (issue 54).
    body: makes the robot's body instead of world2d.Discs, called as Discs is (spider/body3d.py: the six-legged
    robot in MuJoCo); the world around it stays this one.
    apart: no tag in sight from another's plate (see world).
    camera_walls: the agent also gets walls, how far (m) the walls and obstacles are along WALL_RAYS rays across the
    camera's field (see wall_ranges; experiment 77). camera_near: as near as WALL_NEAR, they cannot tell how near (the
    agent gets walls_near, so it knows to take such a ray only as "this near or nearer"). camera_measured: the walls are
    off as the real camera's measured errors (see MEASURED_BIAS: lasting with the place, missed beyond MEASURED_SURE in
    places) instead of by WALL_NOISE.
    energy (with reserve, no hints): the fitness is the energy gained instead of the time awake (issue 45): a sleep's
    charging goes on with the battery full, the charger giving as much as ever, and what the battery cannot hold goes
    to the offspring (an unbounded store); the fitness is that plus the battery's gain over the episode (an empty
    battery counting 0), in batteries, less the touching and the blows (see energy_of); journal, a list, then gets a
    tuple (JOURNAL_COLUMNS) each JOURNAL s of a robot's life and at each of its events: a blow, lying down, getting up,
    the life's end, by its battery or a fall ("tick", "blow", "lie", "rise", "end"; measure the fitness so far, paid
    the starts' price so far, blows their number; a "blow" line at each start that costs, a blow or not). stats then gets "taken" (from
    the chargers), "spent" (the drain), "offspring", "start" and "end" (the battery's), all in batteries.
    known: the agent knows each tag from the start with this chance, drawn for each arena, as a robot that has lived
    there would (where its plate is, not whether it is lit; experiment 90): it gets "known" (n x foods) every decision.
    area (in a flat): a charger per area m² of the flat's rooms, at least foods (see world); where the batch's flats
    have fewer than the most, the tags they lack are absent: never there, known, nor holding any charge (foods is then
    the most). touch_awake: only the touching while up and awake costs (contact_awake), not that lying or getting up:
    its servos released, the robot rubs nothing then (the world audit, experiment 129). start_charge: each life's
    battery at the start is drawn between these (by its seed). net_charge: charge is the time to fill from empty net of
    lying's drain (the mat also feeds the Pi, the board and the servos' electronics while it charges).
    The hints for evolution: meal adds that much
    for every meal, near that much for every minute seeing a tag within NEAR, explore that much for every square of
    the arena CELL wide it has walked into (curiosity: a search that fails still pays a little). agent, if given, decides instead of the
    brains (params and hidden are then ignored): it is called every decision with what the robot senses (a dict, see
    below) and returns the commands (turn, forward, sideways, its wish to lie with sleep, and a fifth column, if any,
    the camera's turn off the body's heading for its next look: PAN_LIMIT); its copies says how many times over the
    seeds are run."""
    if collision is None:
        collision = TOUCH if energy else COLLISION
    if hit is None:
        hit = BLOW if energy else 0.0
    if energy and (not sleep or reserve is None or meal or near or explore):
        raise ValueError("energy needs sleep and reserve (else a charger never runs dry), and no hints: they are not "
                         "energy")
    if agent is None:
        params = np.atleast_2d(params)
        b = len(params)
    else:
        b = agent.copies
    s = len(seeds)
    n = b * s
    inputs = INPUTS + bool(heat)
    seconds = seconds or (HEAT_SECONDS if heat else SECONDS)
    if agent is None:
        w_in, w_out = unpack(np.repeat(params, s, axis=0), hidden, inputs)
    arena, tags, normals, *door = world(seeds, foods, apart, area, DOORS is not None)
    foods = tags.shape[1]
    if area is not None:
        if changing or any(x is not None for x in (remove, restore, move)):
            raise ValueError("area pads the tags with absent ones, which changing, remove, restore and move would "
                             "bring back")
        from spider import flat
        absent = ~flat.present(tags)
    else:
        absent = np.zeros(tags.shape[:2], bool)
    if grow != 1.0:
        arena, tags = (arena[0] * grow, arena[1] * grow, arena[2]), tags * grow
    if standoff:
        tags = tags + standoff * normals
        # Obstacles that would stand in the way of a tag go, as world keeps the way to it clear on its wall.
        clear = np.linalg.norm(arena[1][:, :, None] - tags[:, None], axis=3).min(axis=2) > arena[2] + 2 * RADIUS + 0.3
        arena = (arena[0], arena[1], arena[2] * clear)
    if changing in ("roam", "mixed"):
        remove, block, restore, move = [], [], [], None
        for seed in seeds:
            if changing == "roam" or roaming(seed, share):
                gone, back = roams(seed, foods)
                remove.append(gone), block.append(None), restore.append(back)
            else:
                gone, wall, _ = changes(seed, foods, "alone")
                remove.append(gone), block.append(wall), restore.append(None)
    elif changing:
        remove, block, move = (list(c) for c in zip(*[changes(seed, foods, changing if changing == "alone" else changing == "harder") for seed in seeds]))
    remove = remove if isinstance(remove, list) else [remove] * s
    block = block if isinstance(block, list) else [block] * s
    # Each episode's changes, step by step: which tags go, and which barrier rises.
    removals = {}
    for i, r in enumerate(remove):
        for e in [] if r is None else r if isinstance(r, list) else [r]:
            removals.setdefault(round(e[0] / DT), []).append((i, list(e[1])))
    restore = restore if isinstance(restore, list) else [restore] * s
    returns = {}
    for i, r in enumerate(restore):
        for e in [] if r is None else r if isinstance(r, list) else [r]:
            returns.setdefault(round(e[0] / DT), []).append((i, list(e[1])))
    move = move if isinstance(move, list) else [move] * s
    moves = {}
    for i, m in enumerate(move):
        if m is not None:
            for k, along in zip(np.atleast_1d(m[1]), np.atleast_1d(m[2])):
                wall = (standoff - arena[0][i]) * normals[i, k]
                moves.setdefault(round(m[0] / DT), []).append((i, k, wall + along * np.array([normals[i, k, 1],
                                                                                              normals[i, k, 0]])))
    if MATS_MOVE is not None:
        from spider import flat
        near, far, early, late = (MATS_MOVE + [3600.0, 18000.0])[:4]
        for i, m in enumerate(flat.mat_moves(os.environ["SPIDER_FLAT"], seeds, tags, near, far, early, late)):
            if m is not None:
                moves.setdefault(round(m[0] / DT), []).append((i, m[1], m[2]))
    raising = {}
    if any(k is not None for k in block):
        posts = [np.zeros((0, 2)) if k is None else
                 barrier(h, t[list(k[1])], o[list(k[1])], BARRIER_CLEAR if k[0] <= 0 else 0.0, len(k) > 2 and k[2], gap)
                 for k, h, t, o in zip(block, arena[0], tags, normals)]
        if pad is not None and plate_clear > 0:
            posts = [p[(np.linalg.norm(p[:, None] - (t + dock_out * o)[None], axis=2) >= plate_clear).all(axis=1)]
                     for p, t, o in zip(posts, tags, normals)]
        width = max(map(len, posts))
        extra = np.stack([np.pad(p, ((0, width - len(p)), (0, 0))) for p in posts])
        arena = (arena[0], np.concatenate([arena[1], extra], 1), np.concatenate([arena[2], np.zeros((s, width))], 1))
        door = [np.pad(d, ((0, 0), (0, width)), constant_values=-1) for d in door]
        for i, k in enumerate(block):
            if k is not None:
                raising.setdefault(round(k[0] / DT), []).append((i, np.arange(width) < len(posts[i])))
    discs = (body or Discs)(seeds, b, robust, arena, margin, real)
    if door:
        if body is not None:
            raise ValueError("doors (SPIDER_DOORS) are the flat world's: a body has its own obstacles")
        doors = Doors(seeds, b, np.tile(door[0], (b, 1)), discs)
    measured = CameraErrors(seeds, discs.half) if camera_walls and camera_measured else None
    tags, normals = np.tile(tags, (b, 1, 1)), np.tile(normals, (b, 1, 1))
    absent = np.tile(absent, (b, 1))
    rng = np.random.default_rng([seeds[0], len(seeds), 19])
    mat_rng = np.random.default_rng([seeds[0], len(seeds), 83])
    noise_rng = np.random.default_rng([seeds[0], len(seeds), 103])
    volt_rng = np.random.default_rng([seeds[0], len(seeds), 107])
    if SENSORS_ONLY and known:
        raise ValueError("the mats known from the start (--know-chargers) are an oracle's: not with SPIDER_SENSORS_ONLY")
    if MAT is not None:
        if pad is not None and abs(pad - MAT[0]) > 1e-9:
            raise ValueError(f"two mat tolerances: pad {pad} and SPIDER_MAT's {MAT[0]} (the judge has one)")
        pad, reliability = MAT[0], MAT[1]
        flicker_rng = np.random.default_rng([seeds[0], len(seeds), 97])
    if net_charge and charge is not None:
        charge = gross_charge(charge, life)
    battery = np.tile([np.random.default_rng([seed, 23]).uniform(*start_charge) for seed in seeds], b)
    start = battery.copy()
    remembered = np.tile([np.random.default_rng([seed, 61]).random(foods) < known for seed in seeds], (b, 1)) & ~absent
    # With energy: what the chargers gave, what the drain took, and what the battery could not hold (the offspring's).
    taken, spent, offspring = np.zeros(n), np.zeros(n), np.zeros(n)
    room = np.tile([np.random.default_rng([seed, 37]).uniform(*ROOM) for seed in seeds], b)
    if ODOMETRY is not None:
        errors = np.tile([np.random.default_rng([seed, 79]).normal(size=4) for seed in seeds], (b, 1))
        odo_scale = 1.0 + ODOMETRY[0] * errors[:, 0]
        odo_bias = math.radians(ODOMETRY[1]) * errors[:, 1]
        odo_creep = ODOMETRY[2] * errors[:, 2:]
        gait = ODOMETRY[3] if len(ODOMETRY) > 3 else 0.0
        odo_gait = math.radians(gait) * np.tile([np.random.default_rng([seed, 89]).normal(size=3) for seed in seeds],
                                                (b, 1)) if gait else None
        odo_pos, odo_heading = discs.pos.copy(), np.array(discs.heading, float)
        odo_turn = 1.0 + (GYRO_SCALE[0] + GYRO_SCALE[1] * np.tile(
            [np.random.default_rng([seed, 97]).normal() for seed in seeds], b) if GYRO_SCALE else 0.0)
        stalled = np.zeros(n)  # how long it has touched without a break, for SPIDER_STALL
        slid = np.zeros((n, 2))  # the steps dead-reckoned in that time, in the told frame
    temperature = room + np.tile([np.random.default_rng([seed, 31]).uniform(0, 20) for seed in seeds], b)
    hot, cooled = hot_and_cooled(heat)
    # The measured heat's two parts above the room: a robot that has rested has only the slow one left.
    fast, slow = np.zeros(n), temperature - room
    lying = np.zeros(n, bool)
    overheated = np.zeros(n, bool)
    # An absent tag (area) is gone for good from the start.
    gone = np.where(absent, np.inf, 0.0)
    # The chargers' reserves (with reserve): what each holds, how fast it refills and whether it has gone dark.
    dark = np.zeros((n, foods), bool)
    if reserve is not None:
        stock = reserve * np.tile([np.random.default_rng([seed, 53]).uniform(*STOCKED, foods) for seed in seeds],
                                  (b, 1)) * ~absent
        fill = reserve / np.tile([np.random.default_rng([seed, 59]).uniform(*refill, foods) for seed in seeds],
                                 (b, 1)) * ~absent
        # The refill lost while a plate was full (all of it, and the part before the robot first charged there).
        wasted, wasted_before, eaten = np.zeros(n), np.zeros(n), np.zeros((n, foods), bool)
        stocked, left_life = stock.sum(axis=1), np.zeros(n)
    darks = np.zeros(n)
    eating = np.zeros(n)
    docked = np.zeros(n, bool)
    alive = np.ones(n, bool)
    lived = np.zeros(n)
    fell = np.zeros(n, bool)  # a fall (on six legs in MuJoCo) ends the life, the battery as it is
    contact = np.zeros(n)
    contact_awake = np.zeros(n)
    blows = np.zeros(n)
    paid = np.zeros(n)  # the starts' price: the blows in the flat world, Contacts' in MuJoCo
    if journal is not None and not energy:
        raise ValueError("the journal's measure is the energy's (energy)")
    last_paid, last_lying = paid.copy(), np.zeros(n, bool)
    blowing = Blows(n)
    stopped = np.zeros(n, bool)
    asleep = np.zeros(n, bool)
    since = np.zeros(n)
    getting_up = np.zeros(n)
    transition = np.zeros(n)  # with TRANSITION_DRAIN: the seconds left lying down or getting up
    works = np.ones(n, bool)
    charging = np.zeros(n, bool)
    contact_signal = np.zeros(n, bool)
    hide = (lambda dark: np.zeros_like(dark)) if STOCK_UNSEEN else (lambda dark: dark)
    awake = np.zeros(n)
    sleeps = np.zeros(n)
    meals = np.zeros(n)
    close = np.zeros(n)
    edge = float(np.max(arena[0]))
    cells = int(np.ceil(2 * edge / CELL)) + 1
    visited = np.zeros((n, cells * cells), bool)
    h = np.zeros((n, hidden))
    command = np.zeros((n, 3))
    bumped = np.zeros(n, bool)
    # Each field's record, made at its first step and filled in place: lists of steps stacked at the end held it twice
    # (spider.deaths' 64 episodes of 6 hours in a flat: 9.7 GB, 2026-12-21).
    track = dict.fromkeys(("pos", "heading", "range", "touched", "battery", "seen", "ate", "temperature", "overheated",
                           "gone", "tags", "centres", "radii", "command", "impact", "asleep", "charging", "offspring",
                           "stock", "pan"))
    steps = round(seconds / DT)
    every = round(DECIDE / DT)
    skip = min(int(RECORD_FROM / DECIDE) * every, steps - 1) if record else 0
    sight = Sight(discs) if sight and stats is not None else None
    lag_steps, lag_part = int(camera_lag // DT), camera_lag / DT % 1.0
    views = []
    # The camera's turn off the body's heading (PAN_LIMIT), as the agent's last commands set it (None: never turned),
    # and as the camera last looked (the record's).
    pan = looked = None
    for step in range(steps):
        for i, which in removals.get(step, []):
            gone[np.arange(i, n, s)[:, None], which] = np.inf
        for i, which in returns.get(step, []):
            gone[np.arange(i, n, s)[:, None], which] = 0.0
        for i, k, at in moves.get(step, []):
            tags[i::s, k] = at
        if door:
            doors.step(discs, step * DT, margin)
        for i, up in raising.get(step, []):
            if len(up):  # --plate-clear may have taken every post of the barrier away
                radii = discs.radii.copy()
                radii[i::s, -len(up):] = up * BARRIER_POST
                discs.radii = radii
        ate = np.zeros(n, bool)
        if camera_lag:
            views = (views + [camera(discs, tags, normals, (gone > 0) | hide(dark), rng, pan)])[-(lag_steps + 2):]
        if step % every == 0:
            reading = discs.sense()
            walls = wall_ranges(discs, rng, camera_near, measured, pan) if camera_walls else None
            seen, bearing, distance, which = views[-1] if camera_lag else camera(discs, tags, normals,
                                                                                 (gone > 0) | hide(dark), rng, pan)
            looked = pan
            close += alive * seen * (distance < NEAR) * DECIDE
            if sight is not None:
                sight.look(discs, step * DT, alive, pan)
            if explore:
                ij = np.clip(((discs.pos + edge) / CELL).astype(int), 0, cells - 1)
                visited[np.arange(n)[alive], (ij[:, 0] * cells + ij[:, 1])[alive]] = True
            if sleep:
                d, within = on_mat(discs.pos, tags + dock_out * normals, (gone > 0) | dark, pad)
                was = charging
                lying = alive & asleep & (since >= delay) & works
                if MAT is not None and MAT[2] > 0:
                    lying &= flicker_rng.random(n) >= MAT[2]
                charging = lying & within
                if STOCK_UNSEEN:
                    contact_signal = lying & on_mat(discs.pos, tags + dock_out * normals, gone > 0, pad)[1]
                # A meal is the start of a charge.
                ate = charging & ~was
                if reserve is None:
                    battery[charging] = np.minimum(1.0, battery[charging] + DECIDE / charge)
                else:
                    rows = np.nonzero(charging)[0]
                    k = d[rows].argmin(axis=1)
                    eaten[rows, k] = True
                    if energy:
                        take = np.minimum(DECIDE / charge, stock[rows, k])
                        kept = np.minimum(take, 1.0 - battery[rows])
                        battery[rows] += kept
                        offspring[rows] += take - kept
                        taken[rows] += take
                    else:
                        take = np.minimum(np.minimum(DECIDE / charge, 1.0 - battery[rows]), stock[rows, k])
                        battery[rows] += take
                    stock[rows, k] -= take
                    emptied = stock[rows, k] <= 1e-9
                    dark[rows[emptied], k[emptied]] = True
                    darks[rows[emptied]] += 1
                meals += ate
            elif pad is not None:
                dock = tags + dock_out * normals
                d = np.where(gone > 0, np.inf, np.linalg.norm(discs.pos[:, None] - dock, axis=2))
                on = alive & (d.min(axis=1) < pad) & (np.abs(command).max(axis=1) < still)
                # A meal is a docking; the battery fills while it stays.
                ate = on & ~docked
                docked = on
                battery[on] = np.minimum(1.0, battery[on] + DECIDE / charge)
                meals += ate
            else:
                at = seen & (distance < EAT_RANGE)
                eating = np.where(at, eating + DECIDE, 0.0)
                ate = alive & (eating >= EAT)
            if pad is None and ate.any():
                rows = np.nonzero(ate)[0]
                battery[rows] = 1.0
                gone[rows, which[rows]] = regrow
                eating[rows] = 0.0
                meals += ate
            if camera_lag:
                back = np.minimum(lag_steps + (rng.random(n) < lag_part), len(views) - 1)
                seen, bearing, distance, which = (np.stack(v)[-1 - back, np.arange(n)] for v in zip(*views))
            if real and sleep:
                moving = (asleep & (since <= REAL_SITTING)) | (getting_up > 0)
                blink = moving & (rng.random(n) < BLINK)
                seen, which = seen & ~blink, np.where(blink, -1, which)
            if agent is None:
                x = np.concatenate([np.ones((n, 1)), (reading / SONAR_MAX)[:, None], battery[:, None], seen[:, None],
                                    np.where(seen, bearing / FIELD, 0)[:, None],
                                    np.where(seen, distance / REACH, 0)[:, None]]
                                   + ([heat_level(temperature, heat)[:, None]] if heat else []) + [h], axis=1)
                h = np.tanh(np.einsum("nij,nj->ni", w_in, x))
                command = np.tanh(np.einsum("nij,nj->ni", w_out, np.concatenate([np.ones((n, 1)), h], axis=1)))
            else:
                # The tag's pose as the AprilTag detector gives it; the robot's own pose as perfect odometry would.
                _, told_bearing, told_distance, _ = told_sight((seen, bearing, distance, which), noise_rng)
                told_battery = battery.copy() if not VOLTAGE_NOISE else \
                    battery + VOLTAGE_NOISE * volt_rng.normal(size=n)
                normal = sight_normal(discs, tags, normals, which, looked, told_bearing)
                o = dict(
                    time=step * DT, vanishes=pad is None, dock_out=dock_out, reading=reading, battery=told_battery,
                    seen=seen, bearing=told_bearing, distance=told_distance, which=which,
                    normal=normal if ODOMETRY is None else turned(normal, odo_heading - discs.heading),
                    temperature=sensed(temperature, heat), overheated=overheated.copy(), bumped=bumped.copy(),
                    alive=alive.copy(), pos=discs.pos.copy() if ODOMETRY is None else odo_pos.copy(),
                    heading=discs.heading.copy() if ODOMETRY is None else odo_heading.copy(),
                    asleep=(asleep | (getting_up > 0)).astype(float),
                    charging=(contact_signal if STOCK_UNSEEN else charging).astype(float),
                    # The camera's turn off the body's heading as it looked (radians): the bearing above is the body's.
                    pan=np.zeros(n) if pan is None else pan.copy(),
                    **({} if walls is None else {"walls": walls, "walls_near": camera_near}),
                    **(dict(zip(("mat_seen", "mat_bearing", "mat_distance", "mat_which"),
                                told_sight(camera(discs, tags, normals, (gone > 0) | ~dark, mat_rng, pan),
                                           noise_rng))) if MATS_DARK and not STOCK_UNSEEN else {}),
                    **({"known": remembered} if known else {}),
                    # The fitness so far, as returned at the end: a learner's reward (spider/ppo.py); no brain reads it.
                    score=energy_of(offspring, battery, start, contact_awake if touch_awake else contact, paid,
                                    collision, hit, life) if energy else
                    fitness_of(awake if sleep else lived, contact_awake if touch_awake else contact, blows, meals, close,
                               visited, collision, hit, meal, near, explore),
                    # The world as it is, for a teacher that knows it (spider/oracle.py); no robot's brain reads it,
                    # but for the plates of the tags it knows from the start (known). relit: the longest (s) a charger
                    # emptied stays dark (the slowest refill's REAPPEAR); relight: when (s) each dark one relights, 0
                    # if lit (fast_reflex's --know-relight).
                    truth=dict(pos=discs.pos.copy(), heading=np.array(discs.heading, float).copy(),
                               half=discs.half, centres=discs.centres, radii=discs.radii, tags=tags, normals=normals,
                               gone=np.where(dark, np.inf, gone), dock=tags + dock_out * normals, pad=pad, still=still,
                               relit=REAPPEAR * refill[1] if reserve is not None else np.inf,
                               relight=np.where(dark, step * DT + (REAPPEAR * reserve - stock)
                                                / np.maximum(fill, 1e-12), 0.0)
                               if reserve is not None else np.zeros(dark.shape)))
                if SENSORS_ONLY:
                    # The judged brain: only what the robot's sensors tell it (task-and-progress.md).
                    del o["truth"], o["score"]
                command = np.asarray(agent(o), float)
                if command.shape[1] > 4:
                    pan = np.clip(command[:, 4], -PAN_LIMIT, PAN_LIMIT)
            bumped[:] = False
            if sleep:
                wish = command[:, 3] > 0 if command.shape[1] > 3 else np.zeros(n, bool)
                lie = alive & ~asleep & (getting_up <= 0) & wish
                rise = asleep & ~wish
                sleeps += lie
                works = np.where(lie, rng.random(n) < reliability, works)
                since = np.where(lie, DECIDE, since + DECIDE)  # since it lay down, at the next decision
                getting_up = np.where(rise, wake, np.maximum(getting_up - DECIDE, 0.0))
                transition = np.where(lie, delay, np.where(rise, wake, transition))
                asleep = (asleep | lie) & ~rise
                charging &= asleep
                command[:, :3] *= ~(asleep | (getting_up > 0))[:, None]
            command = command[:, :3]
            command[~alive | overheated] = 0.0
            if camera_lag:
                seen, bearing, distance, which = views[-1]
        # A robot whose battery is flat lies still, and one asleep sits: without this the drift would carry them on.
        dead = ~alive | asleep | (getting_up > 0)
        if dead.any():
            pos, heading = discs.pos.copy(), np.array(discs.heading, float).copy()
        discs.still = dead
        if ODOMETRY is not None:
            was_pos, was_heading = discs.pos.copy(), np.array(discs.heading, float)
            if odo_gait is not None:
                kind = gait_kind(command)
                walking = odo_gait[np.arange(n), np.maximum(kind, 0)] * (kind >= 0)
        touched = discs.move(command) & alive
        if (fallen := getattr(discs, "fallen", None)) is not None:
            fell |= alive & fallen
        if dead.any():
            discs.pos[dead], discs.velocity[dead] = pos[dead], 0.0
            discs.heading = np.where(dead, heading, discs.heading)
        if ODOMETRY is not None:
            # The step in the body's frame as it was, off by the scale and the creep, turned by the gyro's heading.
            d = discs.pos - was_pos
            c, si = np.cos(was_heading), np.sin(was_heading)
            along, across = c * d[:, 0] + si * d[:, 1], -si * d[:, 0] + c * d[:, 1]
            if STALL is not None:
                # Held, not only near (touched counts the margin too): what stopped it this step.
                held = (discs.impact >= 0) & alive & ~dead
                if len(STALL) > 2:
                    free = np.hypot(discs.velocity[:, 1], discs.velocity[:, 2]) * DT
                    held &= np.hypot(along, across) < STALL[2] * free
                stalled = np.where(held, stalled + DT, 0.0)
                blind = (stalled > 0) & (stalled <= STALL[0])
                excess = np.stack([discs.velocity[:, 1] * DT - along, discs.velocity[:, 2] * DT - across], -1)
                excess *= blind[:, None]
                along, across = along + excess[:, 0], across + excess[:, 1]
            along = odo_scale * along - odo_creep[:, 0] * DT * ~dead
            across = odo_scale * across - odo_creep[:, 1] * DT * ~dead
            c, si = np.cos(odo_heading), np.sin(odo_heading)
            walked = np.stack([c * along - si * across, si * along + c * across], -1)
            odo_pos = odo_pos + walked
            if STALL is not None and len(STALL) > 1 and STALL[1]:
                if STALL[1] == 2:
                    added = walked  # all it walked, the true slide along a wall too
                else:
                    # The best a rewind can do: only what the stall added (a body sliding along a wall keeps its way).
                    e = odo_scale[:, None] * excess
                    added = np.stack([c * e[:, 0] - si * e[:, 1], si * e[:, 0] + c * e[:, 1]], -1)
                slid = np.where(blind[:, None], slid + added, 0.0)
                found = blind & (stalled + DT > STALL[0])
                odo_pos = odo_pos - np.where(found[:, None], slid, 0.0)
            turn = (np.array(discs.heading, float) - was_heading + math.pi) % (2 * math.pi) - math.pi
            odo_heading = odo_heading + odo_turn * turn + odo_bias * DT * ~dead
            if odo_gait is not None:
                odo_heading = odo_heading + walking * DT * ~dead
        bumped |= touched
        contact += touched * DT
        if (ledger := getattr(discs, "ledger", None)) is not None:
            # On six legs in MuJoCo: the starts, blows and touching of each physics step (Contacts).
            contact_awake += ledger[2] * alive
            blows += ledger[1] * alive
            paid += ledger[0] * alive
        else:
            contact_awake += (touched & ~dead) * DT
            struck = blowing.step(discs.impact, ~dead)
            blows += struck
            paid += struck
        stopped = discs.impact >= 0
        gone = np.maximum(gone - DT, 0)
        if reserve is not None:
            lost = np.maximum(stock + fill * DT - reserve, 0.0)
            wasted += lost.sum(axis=1)
            wasted_before += (lost * ~eaten).sum(axis=1)
            stock = np.minimum(reserve, stock + fill * DT)
            dark &= stock < REAPPEAR * reserve
        effort = np.abs(command).max(axis=1)
        released = asleep | (overheated if heat == "measured" else False)
        use = alive * DT / life * np.where(released, LYING_DRAIN, drain(command))
        if TRANSITION_DRAIN is not None:
            use = np.where(transition > 1e-9, alive * DT / life * TRANSITION_DRAIN, use)
            transition = np.maximum(transition - DT, 0.0)
        battery -= use
        spent += use
        if sleep:
            awake += alive * ~(asleep | (getting_up > 0)) * DT
        if heat == "measured":
            lying = overheated | asleep
            rise = np.where(lying, 0.0, RISE)
            fast += alive * DT / FAST_TAU * (FAST_SHARE * rise - fast)
            slow += alive * DT / SLOW_TAU * ((1 - FAST_SHARE) * rise - slow)
            temperature = room + fast + slow
        elif heat:
            temperature += alive * DT / HEAT_TAU * (room + STAND_RISE + WALK_RISE * effort - temperature)
        if heat:
            overheated = np.where(overheated, temperature > cooled, temperature >= hot)
            command[overheated] = 0.0
        lived += alive * DT
        if reserve is not None and (dying := alive & (battery <= 0)).any():
            left_life[dying] = stock[dying].sum(axis=1)
        was_alive = alive.copy()
        alive &= (battery > 0) & ~fell
        if journal is not None:
            lying = asleep | (getting_up > 0)
            event = np.where(was_alive & ~alive, "end", np.where(paid > last_paid, "blow", np.where(
                lying & ~last_lying, "lie", np.where(~lying & last_lying, "rise", np.where(
                    (step + 1) % round(JOURNAL / DT) == 0, "tick", ""))))).astype(object)
            event[~was_alive] = ""
            if (wrote := np.flatnonzero(event != "")).size:
                priced = contact_awake if touch_awake else contact
                so_far = energy_of(offspring, battery, start, priced, paid, collision, hit, life)
                for i in wrote:
                    journal.append((int(i), round((step + 1) * DT, 3), event[i], float(so_far[i]),
                                    float(max(battery[i], 0.0)), float(offspring[i]), float(paid[i]),
                                    float(blows[i]), float(priced[i]), bool(lying[i]), bool(alive[i])))
            last_paid, last_lying = paid.copy(), lying
        if record and step >= skip:
            for key, value in zip(track, (discs.pos, discs.heading, reading, touched, battery, seen, ate, temperature,
                                          overheated, np.where(dark, np.inf, gone), tags, discs.centres, discs.radii, command,
                                          np.where(stopped, discs.impact, -1.0), asleep | (getting_up > 0), charging,
                                          offspring, stock if reserve is not None else None,
                                          None if looked is None else looked.astype(np.float32))):
                # Score's light record leaves out what only a film or its trace uses.
                if value is not None and (record != "light" or key not in ("centres", "radii", "charging", "offspring",
                                                                           "stock")):
                    value = np.asarray(value if keep is None else value[keep])
                    if track[key] is None:
                        track[key] = np.zeros((len(value), steps - skip) + value.shape[1:], value.dtype)
                    elif track[key].dtype != value.dtype:
                        track[key] = track[key].astype(np.result_type(track[key], value))
                    track[key][:, step - skip] = value
    priced = contact_awake if touch_awake else contact
    fitness = (energy_of(offspring, battery, start, priced, paid, collision, hit, life) if energy else
               fitness_of(awake if sleep else lived, priced, blows, meals, close, visited, collision, hit, meal, near,
                          explore)).reshape(b, s)
    if stats is not None:
        stats["meals"] = meals.reshape(b, s)
        stats["contact"] = contact.reshape(b, s)
        stats["contact_awake"] = contact_awake.reshape(b, s)
        stats["hits"] = blows.reshape(b, s)
        stats["blows"] = blows.reshape(b, s)
        stats["paid"] = paid.reshape(b, s)
        stats["lived"] = lived.reshape(b, s)
        # How the life ended: 0 lived to its end, 1 the battery ran flat, 2 it fell.
        stats["end_cause"] = np.where(fell, 2, np.where(alive, 0, 1)).reshape(b, s)
        if energy:
            for key, value in (("taken", taken), ("spent", spent), ("offspring", offspring), ("start", start),
                               ("end", np.maximum(battery, 0.0))):
                stats[key] = value.reshape(b, s)
        if sleep:
            stats["awake"] = awake.reshape(b, s)
            stats["asleep"] = (lived - awake).reshape(b, s)
            stats["sleeps"] = sleeps.reshape(b, s)
        if reserve is not None:
            stats["darks"] = darks.reshape(b, s)
            stats["wasted"] = wasted.reshape(b, s)
            stats["wasted_before"] = wasted_before.reshape(b, s)
            stats["left"] = stock.sum(axis=1).reshape(b, s)
        if door:
            stats["doors"] = doors.switches.reshape(b, s)
        if sight is not None:
            seen_share, fresh_share = sight.stats()
            stats["seen"], stats["fresh"] = seen_share.reshape(b, s), fresh_share.reshape(b, s)
        if reserve is not None:
            stats["stocked"] = stocked.reshape(b, s)
            stats["left_life"] = np.where(alive, stock.sum(axis=1), left_life).reshape(b, s)
    if record:
        track = {key: value for key, value in track.items() if value is not None}
        if skip:
            track["from"] = np.full(len(track["pos"]), skip * DT)
        return fitness, track
    return fitness


def evolve(args):
    import cma

    out = Path(args.run)
    state_file = out / "es.pkl"
    provenance.record(out)
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        saved = json.loads((out / "args.json").read_text())
        args.hidden, args.robust = saved["hidden"], saved.get("robust", False)
        args.meal, args.near = saved.get("meal", 0.0), saved.get("near", 0.0)
        args.regrow = saved.get("regrow", REGROW)
        args.margin = saved.get("margin", 0.0)
        args.foods = saved.get("foods", FOODS)
        args.heat = saved.get("heat", False)
        args.life = saved.get("life", LIFE)
        print(f"Resuming {out} at generation {es.countiter}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        inputs = INPUTS + bool(args.heat)
        start = (from_wanderer(args.init, args.hidden, inputs) if args.init
                 else np.zeros(parameter_count(args.hidden, inputs)))
        es = cma.CMAEvolutionStrategy(start, args.sigma,
                                      {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed,
                                       "verbose": -9})
        best_test = -float("inf")
    while es.countiter < args.generations:
        generation, start = es.countiter, time.time()
        seeds = np.random.default_rng(args.seed * 1_000_003 + generation).integers(0, TRAIN_END, args.episodes).tolist()
        candidates = es.ask()
        fitness = run(np.array(candidates), args.hidden, seeds, robust=args.robust, meal=args.meal,
                      near=args.near, regrow=args.regrow, margin=args.margin, foods=args.foods,
                      heat=args.heat, life=args.life).mean(axis=1)
        es.tell(candidates, (-fitness).tolist())
        test = ""
        if generation % 10 == 0 or es.countiter == args.generations:
            value = float(run(np.asarray(es.mean), args.hidden, TEST_SEEDS, robust=args.robust,
                              regrow=args.regrow, margin=args.margin, foods=args.foods, heat=args.heat,
                              life=args.life).mean())
            test = f"{value:.4f}"
            if value > best_test:
                best_test = value
                np.savez(out / "champion.npz", params=np.asarray(es.mean), hidden=args.hidden, generation=generation,
                         test=value)
        seconds = time.time() - start
        with open(out / "fitness.csv", "a") as f:
            f.write(f"{generation},{fitness.max():.4f},{fitness.mean():.4f},{test},{es.sigma:.4f},{seconds:.2f}\n")
        if test:
            print(f"gen {generation}: best {fitness.max():.2f} mean {fitness.mean():.2f} test {test} ({seconds:.2f} s)",
                  flush=True)
        with open(state_file.with_suffix(".tmp"), "wb") as f:
            pickle.dump((es, best_test), f)
        state_file.with_suffix(".tmp").replace(state_file)
    print(f"Best test {best_test:.4f}, champion in {out}/champion.npz")


def score(brain, regrow=REGROW, foods=FOODS, heat=False, life=LIFE):
    """A brain's test scores, nominal and robust; heat: in the world with the servos' heat (a forager with the heat
    input always is)."""
    z = np.load(brain)
    hidden = int(z["hidden"])
    params = z["params"]
    if inputs_of(params, hidden) > INPUTS:
        heat = heat or True
    elif heat:
        params = from_wanderer(brain, hidden, INPUTS + 1)
    seconds = HEAT_SECONDS if heat else SECONDS
    for robust in (False, True):
        fitness, track = run(params, hidden, TEST_SEEDS, record=True, robust=robust, regrow=regrow, foods=foods,
                             heat=heat, life=life)
        lived = (track["battery"] > 0).sum(axis=1) * DT
        touched = track["touched"].sum(axis=1) * DT
        hot = (track["overheated"] & (track["battery"] > 0)).sum(axis=1) * DT
        print(f"{'robust' if robust else 'nominal':8} test {fitness.mean():.3f}: lived {lived.mean():.0f} s of "
              f"{seconds:.0f} (the whole time in {np.mean(lived >= seconds - 1) * 100:.0f} % of episodes), "
              f"{track['ate'].sum(axis=1).mean():.1f} meals, touched {touched.mean():.2f} s"
              + (f", overheated {hot.mean():.0f} s, hottest {track['temperature'].max(axis=1).mean():.0f} °C"
                 if heat else ""))


def show(brain, svg, seeds, robust=False, regrow=REGROW, foods=FOODS, life=LIFE):
    """Draws the brain's episodes: the arena, the tags (green), the path (blue, red where it touched something, purple
    where it stood overheated, fading as the battery runs down), where it ate (orange) and where it died (a black
    cross)."""
    z = np.load(brain)
    heat = inputs_of(z["params"], int(z["hidden"])) > INPUTS
    fitness, track = run(z["params"], int(z["hidden"]), seeds, record=True, robust=robust, regrow=regrow,
                         foods=foods, heat=heat, life=life)
    draw(track, seeds, foods, svg)
    print(f"fitness {fitness.mean():.3f}: {np.round(fitness, 2).tolist()}")


def draw(track, seeds, foods, svg):
    """The episodes recorded (run's track) as an SVG, as show describes."""
    (half, centres, radii), tags, normals = world(seeds, foods)
    size, columns = 420, 2
    scale = min(100, size / (2 * float(np.max(half))))  # a flat is larger than an arena: fit it in
    rows = -(-len(seeds) // columns)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size * columns}" height="{(size + 30) * rows}">',
             '<rect width="100%" height="100%" fill="white"/>']
    for i, seed in enumerate(seeds):
        ox, oy = size * (i % columns) + size / 2, (size + 30) * (i // columns) + size / 2

        def xy(p):
            return ox + p[0] * scale, oy - p[1] * scale

        h = half[i] * scale
        parts.append(f'<rect x="{ox - h:.1f}" y="{oy - h:.1f}" width="{2 * h:.1f}" height="{2 * h:.1f}" '
                     'fill="#f8f8f8" stroke="black" stroke-width="2"/>')
        for c, r in zip(centres[i], radii[i]):
            if r > 0:
                parts.append(f'<circle cx="{xy(c)[0]:.1f}" cy="{xy(c)[1]:.1f}" r="{r * scale:.1f}" fill="#999"/>')
        for t, nrm in zip(tags[i], normals[i]):
            a, b = t + 0.1 * np.array([nrm[1], nrm[0]]), t - 0.1 * np.array([nrm[1], nrm[0]])
            parts.append(f'<line x1="{xy(a)[0]:.1f}" y1="{xy(a)[1]:.1f}" x2="{xy(b)[0]:.1f}" y2="{xy(b)[1]:.1f}" '
                         'stroke="#2e7d32" stroke-width="8"/>')
        path, battery = track["pos"][i], track["battery"][i]
        live = battery > 0
        for k in range(0, len(path) - 1, 2):
            if not live[k]:
                break
            colour = ("red" if track["touched"][i, k] else "purple" if track["overheated"][i, k] else "#1565c0")
            opacity = 0.25 + 0.75 * min(1.0, max(battery[k], 0))
            (x1, y1), (x2, y2) = xy(path[k]), xy(path[min(k + 2, len(path) - 1)])
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
                         f'stroke-opacity="{opacity:.2f}" stroke-width="1.5"/>')
        for p in path[track["ate"][i]]:
            parts.append(f'<circle cx="{xy(p)[0]:.1f}" cy="{xy(p)[1]:.1f}" r="6" fill="orange"/>')
        if not live[-1]:
            x, y = xy(path[np.argmin(live)])
            parts.append(f'<path d="M{x - 7:.1f},{y - 7:.1f}L{x + 7:.1f},{y + 7:.1f}M{x - 7:.1f},{y + 7:.1f}'
                         f'L{x + 7:.1f},{y - 7:.1f}" stroke="black" stroke-width="3"/>')
        lived = live.sum() * DT
        parts.append(f'<text x="{ox - h:.1f}" y="{oy + size / 2 + 20:.1f}" font-family="sans-serif" font-size="14">'
                     f'seed {seed}: lived {lived:.0f} s, {track["ate"][i].sum()} meals</text>')
    parts.append("</svg>")
    Path(svg).write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evolve")
    e.add_argument("--run", required=True)
    e.add_argument("--generations", type=int, default=1000)
    e.add_argument("--population", type=int, default=64)
    e.add_argument("--episodes", type=int, default=16)
    e.add_argument("--hidden", type=int, default=8)
    e.add_argument("--sigma", type=float, default=0.5)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--robust", type=float, nargs="?", const=1.0, default=0.0,
                   help="every episode (or this share of them) with its own sonar, speeds and lag")
    e.add_argument("--regrow", type=float, default=REGROW, help="how long a tag eaten is gone (s)")
    e.add_argument("--margin", type=float, default=0.0, help="closer than that to anything (m) counts as touching")
    e.add_argument("--foods", type=int, default=FOODS, help="how many tags (at most 4 in the square arena)")
    e.add_argument("--init", help="start from this brain: a forager, or a wanderer (spider/world2d.py)")
    e.add_argument("--heat", nargs="?", const="guess", default=False, choices=("guess", "measured"),
                   help="the servos warm up and can overheat; the brain feels it (guessed or measured on the robot)")
    e.add_argument("--life", type=float, default=LIFE, help="how long the battery lasts standing (s)")
    e.add_argument("--meal", type=float, default=0.0, help="hint: fitness for every meal")
    e.add_argument("--near", type=float, default=0.0, help="hint: fitness for every minute seeing a tag within NEAR")
    c = sub.add_parser("score")
    c.add_argument("brain")
    c.add_argument("--regrow", type=float, default=REGROW)
    c.add_argument("--foods", type=int, default=FOODS)
    c.add_argument("--heat", nargs="?", const="guess", default=False, choices=("guess", "measured"),
                   help="in the world with the servos' heat (guessed or measured on the robot)")
    c.add_argument("--life", type=float, default=LIFE)
    s = sub.add_parser("show")
    s.add_argument("brain")
    s.add_argument("svg")
    s.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS[:4])
    s.add_argument("--robust", action="store_true")
    s.add_argument("--regrow", type=float, default=REGROW)
    s.add_argument("--foods", type=int, default=FOODS)
    s.add_argument("--life", type=float, default=LIFE)
    args = parser.parse_args()
    if args.command == "evolve":
        evolve(args)
    elif args.command == "score":
        score(args.brain, args.regrow, args.foods, args.heat, args.life)
    else:
        show(args.brain, args.svg, args.seeds, args.robust, args.regrow, args.foods, args.life)


if __name__ == "__main__":
    main()
