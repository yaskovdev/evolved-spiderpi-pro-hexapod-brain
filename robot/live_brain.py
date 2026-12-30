"""
Runs on the Mac: an evolved brain of the flat world (planner2d's reflex, with sleep: experiment 64) drives the real
robot, whose body (robot/body_server.py) walks the gait and tells what it senses. The flat world's rules live here, as
forage2d.run has them: the battery and the servos' heat are virtual (the measured heat), and the robot charges asleep,
from SIT s after it lay down, while its centre is within the pad of a plate (forage2d.DOCK in front of a tag); asleep it
lies down. Its pose is the gyro's heading and the translation the flat world's model of the gait gives the commands
(world2d.Discs.move, with the measured speeds), put right by each sighting of a tag whose pose is known: the first sighting of a tag
places it (its normal from the tag's two upright edges, tag_camera.posed). A brain that learnt with chargers that run
dry (reserve) gets them here too (Plates): each plate's store is virtual, and a plate emptied goes dark, its tag hidden
from the brain (still used for the pose) until it has refilled. A brain that learnt with the camera's wall ranges
(camera_walls) gets them from the body's frames (Eyes): the body must hold its arm where they were measured
(body_server.py arm=550:91:450, session.CAMERA_POSE).

A brain of the tagless world (forage2d.MATS: run with the world's environment as its run had it, SPIDER_MATS=1 and
SPIDER_MATS_DARK, SPIDER_MAT, SPIDER_POSE_FIX, SPIDER_EXTENT or SPIDER_FLAT for its map's size) charges on mats, green
discs on the floor, found in the body's frames (robot/mat_detector.py, with the same arm): a mat found farther than
--mat-merge from every mat mapped is mapped where it is seen once seen there in --mat-confirm decisions (none more than
--mat-expire s apart), else it puts the pose right as a known tag does (Pose.saw_mats). With SPIDER_MAT_SLAM the brain's
mat filter (spider/mat_slam.py, exp260) mends the pose and the mats' marks and finds itself which mat a sighting is, as
in the model (SPIDER_MAT_CONFIRM, exp264): Pose's mats are then the world's, as the model's true mats, each mapped at
once where the filter believes it is seen (Pose.believe), and tell only which real mat is dark (Plates) and which mark
of the filter's it is (its position, spread, refused sightings and mats not mapped yet in the log); the brain is told
the nearest lit mat in the tagless world's sight (forage2d.in_mat_sight: in the field, from MAT_NEAR ahead to REACH,
from any side; its normal the line of sight), and with SPIDER_MATS_DARK the nearest dark one apart (mat_which); the
robot charges asleep while its centre is within the pad (SPIDER_MAT's, else the world's) of a lit mat's mapped centre
(with the filter, of its mark of the mat).

The body tells a stall (robot/stall.py: the pitch calm under a forward command, found ~2 s after the contact): with
--stall hold the pose does not advance while it lasts, with --stall rewind it also takes back the walk of the last
--stall-rewind s as the stall is found (the model's SPIDER_STALL, wiki experiment 256); off only logs it. hold is the
default, as the model's world decided (experiment 258: SPIDER_STALL=2.2,0,0.3).

    python robot/live_brain.py runs/exp64-sleep-place-at-once-seed1/champion.npz --robot 192.168.1.161
        [--seconds 900] [--battery 0.5] [--seed 0] [--still] [--out live.jsonl] [--world-args "FLAGS"] [--frames DIR]
        [--mat-merge 0.75] [--mat-confirm 2] [--mat-expire 10] [--stall off|hold|rewind] [--stall-rewind 2.2]

The brain's args.json (next to it) gives its world (life, pad, charge, heat, reserve, refill, fitness) and its reflex's
settings (planner2d.reflex_of; with teach, the teacher's); --world-args gives planner2d score's flags instead (as a
launch script ran the brain, e.g. spider.deaths' "--teach ... --sleep --real ..."), the rest from args.json. --seed: the
plates' draws (their stores at the start and refilling times). --still: the brain thinks but the robot stands (to check
the camera and the map). Every decision goes as a JSON line into --out: the senses, the pose, the map's tags (or mats),
the mats found ([bearing, distance, score]) and those not yet mapped ([sightings, position]), the commands and the
virtual state. time, pos and heading are the observation given to the brain. sent_time, sent_pos and sent_heading
include the time spent deciding and waiting for the command acknowledgement. Both times are seconds from the start.
With --frames, each frame the body sent goes into DIR (robot/mat_eval.py reads them again). Ctrl-C lays the robot down.
"""
import argparse
import base64
import json
import math
import os
import shlex
import socket
import sys
import time

import cv2
import numpy as np

import eyes_video
import floor_seg
import mat_detector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from spider import forage2d, mat_slam, planner2d, world2d  # noqa: E402

# How much of the pose a sighting of a known tag puts right: the camera's distance is good to a few cm, the gait's
# model drifts a few cm a metre.
TRUST = 0.5
# The gait's real speeds (m/s per unit of command) on the parquet, filmed (robot/captures/live-20261212): fitted to the
# brain's own mixed commands of the first run (run1.jsonl; full commands alone, plan.jsonl, give forward 0.173 and
# back 0.19), well below the flat world's (world2d: 0.235, 0.19, 0.088); 1.25 times those on 2026-12-28 (exp262, the
# overhead camera's truth over 41 s of the brain's walking, 1.09 and 1.37 in two walks, the battery at 12.1 V).
FORWARD, BACK, SIDE = 0.188, 0.160, 0.088
# The camera's height (m) and pitch (degrees) with the arm at session.CAMERA_POSE, for the wall ranges (Eyes) and the
# mats (mat_detector): 16.9° on 2026-12-13; on 2026-12-28 the mats' distances read 13-23 % long against the overhead
# camera, and 19.0-19.5° fitted them (exp262), the arm held 5 units (1.2°) lower at both the shoulder and the elbow.
CAMERA_HEIGHT, CAMERA_PITCH = 0.39, 19.0
# The mat filter's (spider/mat_slam.py) errors on this robot, measured against the overhead camera (exp262): a mat's
# bearing off 1-8°, its distance 3-13 % (with CAMERA_PITCH), the gait's speed 1.09-1.37 times FORWARD's of 2026-12-12
# from walk to walk and day to day, a second's step off the model by 0.0055-0.017 m² a metre (the gait slides), the
# heading 6° off after lying down and getting up. Run again over walk 3 (robot/pose_truth.py --replay), these keep the
# truth inside the filter's 95 % circle 85 times in 90 (the filter's own defaults: once). SPIDER_MAT_SLAM's own
# numbers (other than "1") take their place.
SLAM_BEARING, SLAM_DISTANCE, SLAM_SCALE_SD, SLAM_Q_WALK, SLAM_Q_TURN = 6.0, 0.10, 0.15, 0.008, 2.0
# A brain whose map learnt with the flat world's true walls cannot run here.
TRUTH = ("know_walls", "clean_map")
# The camera's wall ranges: a frame older than FRESH s is not used; the floor's colour (Eyes) is the last COLOURS
# frames', made anew every RENEW frames.
FRESH = 0.5
COLOURS = 60
RENEW = 10
# A mat found farther than MERGE (m) from every mat mapped is a new one, mapped only once seen in CONFIRM decisions, the
# last no more than EXPIRE s after the one before: the brain's mat filter's (spider/mat_slam.py, which says why).
MERGE, CONFIRM, EXPIRE = mat_slam.MERGE, mat_slam.CONFIRM, mat_slam.EXPIRE
# The walk a stall's finding takes back (s): the model's (SPIDER_STALL's) delay, the detector's median 2.2 s
# (wiki experiment 255).
REWIND = 2.2


class ApproachStopped(Exception):
    """The body ended the walk before it could act on this message."""


class Body:
    """The robot's body over TCP: tell sends the commands and gets what it sensed."""

    def __init__(self, host, port):
        self.socket = socket.create_connection((host, port), timeout=10)
        self.stream = self.socket.makefile("rw")

    def tell(self, command, lie, end=False, frame=False):
        message = {"command": [float(c) for c in command], "lie": bool(lie), "end": end}
        self.stream.write(json.dumps({**message, "frame": True} if frame else message) + "\n")
        self.stream.flush()
        reply = json.loads(self.stream.readline())
        if reply.get("stop"):
            raise ApproachStopped(reply["stop"])
        return reply


class Pose:
    """Where the robot is in the world of its start (x forward at the start, y left), by odometry and the tags."""

    def __init__(self, merge=MERGE, confirm=CONFIRM, expire=EXPIRE):
        self.pos, self.velocity = np.zeros(2), np.zeros(3)
        self.heading, self.offset = 0.0, None
        self.tags = {}  # real id -> (index for the brain, position, normal angle)
        self.merge, self.confirm, self.expire = merge, confirm, expire
        self.candidates = []  # mats seen, not yet mapped: [sightings' positions, last decision, its time]
        self.decision = 0
        self.steps = []  # the walk's recent moves: (start s, end s, translation)
        # With the brain's mat filter (SPIDER_MAT_SLAM) the position and heading it believes (believe): the mats are
        # placed and matched, and the pad found, from those, and a sighting no longer puts pos right (pos stays the
        # dead-reckoned one the brain is told, which the filter mends itself).
        self.believed = None
        # With the filter: the filter's mark (index) of each mat (key) of the world's (link).
        self.marks = {}

    def walked(self, command, start_heading, end_heading, seconds, now=None, *, elapsed=False):
        """The gait's model (world2d.Discs.move, the measured speeds, no drift) over the seconds, the heading the
        gyro's; with now (s), the move is kept for rewind. Exp309 tests elapsed-time velocity updates separately
        from the original fixed tick used for both the live decisions and their historical replay."""
        was = self.pos.copy()
        steps = max(1, round(seconds / world2d.DT))
        turn, forward, side = command
        target = np.array([turn * world2d.TURN, (FORWARD if forward > 0 else BACK) * forward,
                           side * SIDE])
        blend = (seconds / steps if elapsed else world2d.DT) / world2d.LAG
        for k in range(steps):
            self.velocity += (target - self.velocity) * blend
            h = start_heading + (end_heading - start_heading) * (k + 0.5) / steps
            c, s = math.cos(h), math.sin(h)
            self.pos += seconds / steps * np.array([c * self.velocity[1] - s * self.velocity[2],
                                                    s * self.velocity[1] + c * self.velocity[2]])
        self.heading = end_heading
        if now is not None:
            self.steps = [m for m in self.steps if m[1] > now - 10.0] + [(now - seconds, now, self.pos - was)]

    def rewind(self, now, seconds):
        """Takes back the moves of the last seconds before now (a part of one that began earlier)."""
        for start, end, move in self.steps:
            share = max(0.0, end - max(start, now - seconds)) / max(end - start, 1e-9)
            self.pos -= min(share, 1.0) * move
        self.steps = []

    def stop(self):
        self.velocity[:] = 0.0

    def eye(self):
        pos, heading = self.where()
        return pos + forage2d.CAMERA_X * np.array([math.cos(heading), math.sin(heading)])

    def where(self):
        """The position and heading the mats are placed from: the filter's (believe) or the dead-reckoned ones."""
        if self.believed is None:
            return self.pos, self.heading
        pos, turn = self.believed
        return pos, self.heading + turn

    def believe(self, slam, memory):
        """Takes the brain's mat filter's position and heading (memory's, mended) and its marks of the mats linked."""
        self.believed = (memory.pos[0].copy(), float(memory.heading[0]) - self.heading)
        for key, k in self.marks.items():
            index, _, facing = self.tags[key]
            self.tags[key] = (index, slam.mark(0, k), facing)

    def link(self, keys, slam):
        """The world's mats seen this decision (keys, saw_mats') taken for the filter's marks (slam.which: the one
        sighting a decision mat_detector finds)."""
        ks = [int(w[0]) for w in slam.which.values() if w[0] >= 0]
        if len(keys) == 1 and ks:
            self.marks[keys[0]] = ks[0]

    def charged_by(self):
        """The world's mats a charge may be counted on: with the filter those it has mapped, else all."""
        return [key for key in self.tags if self.believed is None or key in self.marks]

    def saw(self, tags, hidden=()):
        """Maps new tags, puts the pose right by known ones; returns the nearest one the flat world's camera would see
        (forage2d.camera: in the field, within REACH, not too slanted, not hidden: a dark plate's) as (seen, bearing,
        distance, which, normal)."""
        best = (False, 0.0, 0.0, -1, np.zeros(2))
        for i, bearing, distance, normal in tags:
            angle = self.heading + bearing
            v = distance * np.array([math.cos(angle), math.sin(angle)])
            if i not in self.tags:
                self.tags[i] = (len(self.tags), self.eye() + v, self.heading + normal)
            else:
                index, at, _ = self.tags[i]
                self.pos += TRUST * (at - v - self.eye())
            index, at, facing = self.tags[i]
            n = np.array([math.cos(facing), math.sin(facing)])
            if (i not in hidden and abs(bearing) < forage2d.FIELD and distance < forage2d.REACH
                    and -(v @ n) / distance > math.cos(forage2d.SLANT) and (not best[0] or distance < best[2])):
                best = (True, bearing, distance, index, n)
        return best

    def candidate(self, at, now, new):
        """A sighting at farther than merge from every mat mapped: the key of the mat it maps (at its sightings' mean)
        once seen in confirm decisions, else None. Candidates unseen for expire s are forgotten; a sighting not new
        (held while the robot lies) confirms nothing."""
        self.candidates = [c for c in self.candidates if now - c[2] <= self.expire]
        near = min(self.candidates, key=lambda c: np.linalg.norm(np.mean(c[0], 0) - at), default=None)
        if near is None or np.linalg.norm(np.mean(near[0], 0) - at) > self.merge:
            if not new:
                return None
            near = [[], None, now]
            self.candidates.append(near)
        if new and near[1] != self.decision:
            near[0].append(at)
            near[1], near[2] = self.decision, now
        if len(near[0]) < self.confirm:
            return None
        self.candidates.remove(near)
        key = len(self.tags)
        self.tags[key] = (key, np.mean(near[0], 0), 0.0)
        return key

    def saw_mats(self, found, hidden=(), now=None, new=True):
        """The tagless world's (forage2d.MATS) saw: maps the mats found (mat_detector.detect's bearing and distance from
        the eye), each one farther than merge from every mat mapped a new one once confirmed (candidate; its index its
        key in tags, facing 0, so its plate is the mat itself), else the nearest, which puts the pose right as a known
        tag does. now: the time (s; else the decisions made, one a DECIDE); new: the sightings are this decision's own,
        not held. Returns the nearest lit mat (not hidden) and the nearest dark one the camera of the tagless world
        would see (in the field, from MAT_NEAR to REACH, from any side), each as (seen, bearing, distance, which,
        normal: the line of sight, mat to eye, as forage2d.sight_normal), and the keys of the mapped mats found."""
        self.decision += 1
        now = self.decision * world2d.DECIDE if now is None else now
        lit = dark = (False, 0.0, 0.0, -1, np.zeros(2))
        keys = []
        for bearing, distance in found:
            angle = self.where()[1] + bearing
            v = distance * np.array([math.cos(angle), math.sin(angle)])
            at = self.eye() + v
            key, gap = min(((k, float(np.linalg.norm(p - at))) for k, (_, p, _) in self.tags.items()),
                           key=lambda x: x[1], default=(None, math.inf))
            if gap > self.merge:
                key = self.candidate(at, now, new)
                if key is None:
                    continue
            elif self.believed is None:
                self.pos += TRUST * (self.tags[key][1] - at)
            keys.append(key)
            if forage2d.in_mat_sight(bearing, distance):
                sight = (True, bearing, distance, self.tags[key][0], -v / distance)
                if key in hidden:
                    dark = sight if not dark[0] or distance < dark[2] else dark
                else:
                    lit = sight if not lit[0] or distance < lit[2] else lit
        return lit, dark, keys


def slam_record(slam, pose):
    """The mat filter's part of a decision's log line (none without SPIDER_MAT_SLAM): the position and heading it
    believes, the position's spread (m), the sightings it used and refused so far and the mats it took for moved."""
    if slam is None or pose.believed is None:
        return {}
    pos, heading = pose.where()
    record = dict(believed=np.round(pos, 3).tolist(), believed_heading=round(heading, 4),
                  spread=round(float(slam.spread()[0]), 3), mended=int(slam.mended[0]), refused=int(slam.refused[0]),
                  moved=int(slam.moved[0]))
    if slam.belief is not None:
        record["hypotheses"] = [dict(time=t, modes=[dict(mark=m.mark, weight=m.weight, pos=m.position.tolist(),
                                                        point=m.point.tolist(), pairs=m.pairs) for m in modes])
                                for t, modes in slam.hypotheses(0)]
    return record


def walls_of(rays, near):
    """eyes_video.rays as the brain learnt them (forage2d.wall_ranges): a ray that sees nothing within WALL_REACH reads
    WALL_REACH; with near (camera_near) none reads nearer than WALL_NEAR, and one that sees no floor (it tells only that
    something is that near or nearer) reads WALL_NEAR, which the brain's map passes over (forage2d.wall_bound)."""
    walls = np.clip([forage2d.WALL_REACH if nothing else d for _, _, _, d, _, nothing in rays], 0.02,
                    forage2d.WALL_REACH)
    if near:
        bound = np.array([b for _, _, _, _, b, _ in rays])
        walls = np.where(bound, forage2d.WALL_NEAR, np.maximum(walls, forage2d.WALL_NEAR))
    return walls


class Eyes:
    """The camera's wall ranges from the body's frames: where the floor ends along each of the WALL_RAYS rays
    (eyes_video.rays; the floor SegFormer's with the colour model's band nearer than floor_seg.BAND, as tuned:
    floor_seg.Learned), seen from the height h (m) and pitch (radians) measured with the arm at session.CAMERA_POSE.
    The pitch stays fixed (following the body's tilt changed the Ranges session's bench by half a point). Each ray
    reads its whole sector as the model's do (forage2d.WALL_SECTOR, SPIDER_WALL_SECTOR)."""

    def __init__(self, near, h=0.39, pitch=math.radians(16.9), *, seg=None):
        self.near, self.h, self.pitch = near, h, pitch
        self.seg = floor_seg.FloorSeg() if seg is None else seg
        self.learned, self.recent, self.count = None, [], 0

    def floor(self, jpeg):
        """Advance the colour history once per fresh JPEG and segment the frame."""
        self.recent = (self.recent + [jpeg])[-COLOURS:]
        if self.learned is None:
            self.learned = floor_seg.Learned(self.recent, self.seg, h=self.h)
        elif self.count % RENEW == 0:
            self.learned.colour = eyes_video.floor_model(self.recent)
        self.count += 1
        frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        return frame, self.learned.mask(frame, self.pitch)

    def ranges(self, jpeg):
        """The ranges in a frame (a JPEG's bytes as uint8)."""
        _, floor = self.floor(jpeg)
        return walls_of(eyes_video.mask_rays(floor, self.learned.gap, self.h, self.pitch, forage2d.WALL_SECTOR),
                        self.near)


class Plates:
    """Chargers that run dry, as forage2d.run's reserve: each plate holds reserve full batteries at most, refills from
    empty in its own time drawn from refill (s), and starts with a random part of its reserve (forage2d.STOCKED); a
    plate emptied goes dark until it holds forage2d.REAPPEAR of its reserve again. A plate is met when its tag is first
    seen, filled as if it had refilled since the start."""

    def __init__(self, reserve, refill, rng):
        self.reserve, self.refill, self.rng = reserve, refill, rng
        self.stock, self.fill, self.dark = {}, {}, set()

    def meet(self, tag, elapsed):
        if tag not in self.stock:
            self.fill[tag] = self.reserve / self.rng.uniform(*self.refill)
            start = self.reserve * self.rng.uniform(*forage2d.STOCKED)
            self.stock[tag] = min(self.reserve, start + self.fill[tag] * elapsed)

    def refilled(self, seconds):
        for tag in self.stock:
            self.stock[tag] = min(self.reserve, self.stock[tag] + self.fill[tag] * seconds)
            if self.stock[tag] >= forage2d.REAPPEAR * self.reserve:
                self.dark.discard(tag)

    def take(self, tag, amount):
        """What the plate gives of amount; emptied, it goes dark."""
        given = min(amount, self.stock[tag])
        self.stock[tag] -= given
        if self.stock[tag] <= 1e-9:
            self.dark.add(tag)
        return given


def world_of(brain, flags=None):
    """The brain's world: its run's args.json (next to it), or with flags (planner2d score's, as a run gave them, e.g.
    spider.deaths' in a launch script) those as score reads them, the rest from args.json (planner2d.settings)."""
    if flags is None:
        return json.load(open(os.path.join(os.path.dirname(brain), "args.json")))
    got, score, argv = {}, planner2d.score, sys.argv
    planner2d.score = lambda a: got.update(vars(planner2d.settings(a.brain, a)))
    sys.argv = ["planner2d", "score", brain, *shlex.split(flags)]
    try:
        planner2d.main()
    finally:
        planner2d.score, sys.argv = score, argv
    return got


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("brain")
    parser.add_argument("--robot", default="192.168.1.161")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--seconds", type=float, default=900.0)
    parser.add_argument("--battery", type=float, default=0.5)
    parser.add_argument("--room", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--still", action="store_true")
    parser.add_argument("--one-approach", action="store_true",
                        help="begin with a settled standing view and stop after the first lie command "
                             "(use with body_server.py limit=25)")
    parser.add_argument("--out", default="live.jsonl")
    parser.add_argument("--world-args", metavar="FLAGS",
                        help="planner2d score's flags the brain ran with (one string), in place of its args.json's")
    parser.add_argument("--frames", metavar="DIR",
                        help="save every frame the body sends into DIR (JPEG, DECISION-TIME.jpg, its name in the log)")
    parser.add_argument("--mat-merge", type=float, default=MERGE,
                        help="m: a mat found farther from every mat mapped is a new one (default %(default)s; with "
                             "SPIDER_MAT_SLAM the filter's: SPIDER_MAT_CONFIRM's)")
    parser.add_argument("--mat-confirm", type=int, default=CONFIRM,
                        help="decisions a new mat must be seen in before it is mapped (default %(default)s; with "
                             "SPIDER_MAT_SLAM the filter's)")
    parser.add_argument("--mat-expire", type=float, default=EXPIRE,
                        help="s: a mat not yet mapped is forgotten when unseen this long (default %(default)s; with "
                             "SPIDER_MAT_SLAM the filter's)")
    parser.add_argument("--stall", choices=("off", "hold", "rewind"), default="hold",
                        help="a stall the body tells: only logged, the pose held while it lasts, or held and its walk "
                             "taken back (default %(default)s)")
    parser.add_argument("--stall-rewind", type=float, default=REWIND,
                        help="s of walk --stall rewind takes back as a stall is found (default %(default)s)")
    args = parser.parse_args()
    world = world_of(args.brain, args.world_args)
    mats = forage2d.MATS
    life, pad, charge = world["life"], world["pad"], world["charge"]
    if mats and forage2d.MAT is not None:
        pad = forage2d.MAT[0]
    heat = world.get("heat") or "guess"
    delay = forage2d.SIT if world.get("delay") is None else world["delay"]
    dock_out = 0.0 if mats else world.get("dock_out") or forage2d.DOCK
    truth = [key for key in TRUTH if world.get(key)]
    if truth:
        parser.error(f"the brain's map learnt with the flat world's true walls ({', '.join(truth)}), "
                     "which the robot does not know")
    model = planner2d.Model(os.path.join(ROOT, world["model"]))
    params = np.load(args.brain)["params"][None]
    brain = planner2d.reflex_of(model, params, 1, argparse.Namespace(**world), teach=bool(world.get("teach")))
    plates = None
    if world.get("reserve") is not None:
        plates = Plates(world["reserve"], tuple(world.get("refill") or planner2d.REFILL),
                        np.random.default_rng(args.seed))
    # With the energy score a plate gives its full rate while the battery is full (forage2d.run's offspring).
    energy = world.get("fitness") == "energy"
    eyes = Eyes(bool(world.get("camera_near")), CAMERA_HEIGHT, math.radians(CAMERA_PITCH)) \
        if world.get("camera_walls") else None
    if mat_slam.SLAM == "1":
        mat_slam.BEARING, mat_slam.DISTANCE = math.radians(SLAM_BEARING), SLAM_DISTANCE
        mat_slam.SCALE_SD, mat_slam.Q_WALK, mat_slam.Q_TURN = SLAM_SCALE_SD, SLAM_Q_WALK, math.radians(SLAM_Q_TURN) ** 2
    walls, framed, warned = None, False, False

    body = Body(args.robot, args.port)
    # With the filter, mapping is the brain's (spider/mat_slam.py): the world's mats need no confirming.
    if mat_slam.SLAM:
        mat_slam.MERGE, mat_slam.CONFIRM, mat_slam.EXPIRE = args.mat_merge, args.mat_confirm, args.mat_expire
    pose = Pose(args.mat_merge, 1 if mat_slam.SLAM else args.mat_confirm, args.mat_expire)
    if args.frames:
        os.makedirs(args.frames, exist_ok=True)
    decision = 0
    battery, room = args.battery, args.room
    fast, slow, temperature = 0.0, 0.0, args.room
    hot, cooled = forage2d.hot_and_cooled(heat)
    overheated = asleep = charging = False
    since = getting_up = 0.0
    command = np.zeros(3)
    reading, last_echo = world2d.SONAR_MAX, None
    sensed = body.tell(command, lie=True)
    start = last = time.time()
    heading0 = sensed["heading"]
    lie = not args.one_approach
    awake = 0.0
    held = []
    stalled = False
    out = open(args.out, "w")
    try:
        if args.one_approach:
            while True:
                sensed = body.tell(command, False)
                if not sensed["lying"]:
                    break
                if time.time() - start > 7.:
                    raise RuntimeError("body did not stand up")
                time.sleep(0.2)
            start = last = time.time()
            heading0 = sensed["heading"]
        while time.time() - start < args.seconds and battery > 0:
            wait = start + math.ceil((time.time() - start) / world2d.DECIDE + 1e-6) * world2d.DECIDE - time.time()
            time.sleep(max(0.0, wait))
            now = time.time()
            dt = now - last
            last = now
            before = pose.heading
            sensed = body.tell(command, lie, frame=eyes is not None or mats or bool(args.frames))
            decision += 1
            heading = sensed["heading"] - heading0
            moving = not (lie or sensed["lying"] or getting_up > 0)
            was_stalled, stalled = stalled, moving and bool(sensed.get("stalled"))
            if stalled and args.stall != "off":
                if not was_stalled and args.stall == "rewind":
                    pose.rewind(now - start, args.stall_rewind)
                pose.stop()
                pose.heading = heading
            elif moving:
                pose.walked(command, before, heading, dt, now - start)
            else:
                pose.stop()
                pose.heading = heading
            # The virtual body over the last dt, as forage2d.run's steps.
            released = asleep or (overheated and heat == "measured")
            battery -= dt / life * (forage2d.LYING_DRAIN if released else float(forage2d.drain(command)))
            if heat == "measured":
                rise = 0.0 if (overheated or asleep) else forage2d.RISE
                fast += dt / forage2d.FAST_TAU * (forage2d.FAST_SHARE * rise - fast)
                slow += dt / forage2d.SLOW_TAU * ((1 - forage2d.FAST_SHARE) * rise - slow)
                temperature = room + fast + slow
            overheated = temperature > cooled if overheated else temperature >= hot
            awake += dt * (not (asleep or getting_up > 0))
            # Older bodies report only the latest range. Do not count a possibly held echo twice.
            echo = sensed.get("sonar_seq", sensed["reading"])
            sonar_fresh = sensed["reading"] is not None and echo != last_echo
            last_echo = echo
            if sensed["reading"] is not None:
                # As the flat world's sonar: no echo (the board's 65.535 m) reads its reach.
                reading = min(max(sensed["reading"], 0.02), world2d.SONAR_MAX)
            # Lying down, lying or getting up the robot stays where it is, so it sees what it saw: the flat world's camera
            # does, while the real one, moving with the body, misses the tag for a moment (and the brain woke at once).
            # The mats as the tags, found in the latest frame (the detector's geometry is the standing body's).
            jpeg = np.frombuffer(base64.b64decode(sensed["frame"]), np.uint8) \
                if "frame" in sensed and sensed["frame_age"] < FRESH else None
            frame_fresh = moving and (jpeg is not None if mats else bool(sensed["tags"]))
            if args.one_approach and not frame_fresh:
                print("no fresh standing frame, ending approach", flush=True)
                break
            saved = None
            if args.frames and "frame" in sensed:
                saved = f"{decision:05d}-{now - start:07.2f}.jpg"
                with open(os.path.join(args.frames, saved), "wb") as f:
                    f.write(base64.b64decode(sensed["frame"]))
            if mats:
                found = mat_detector.detect(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), CAMERA_HEIGHT, CAMERA_PITCH) \
                    if moving and jpeg is not None else None
                detected = ([] if found is None else [found]) if moving else held
                held, tags = detected, []
            else:
                tags = sensed["tags"] if sensed["tags"] or moving else held
                held = tags
            if plates:
                plates.refilled(dt)
                for i, *_ in tags:
                    plates.meet(i, now - start)
            dark = plates.dark if plates else set()
            # The walls as the tags: lying down, lying or getting up it sees what it saw.
            framed = framed or "frame" in sensed
            if eyes is not None and moving and jpeg is not None:
                walls = eyes.ranges(jpeg)
            if (eyes is not None or mats) and not framed and now - start > 10 and not warned:
                print("warning: the body sends no frames: the brain's map takes the sonar alone"
                      + (", and it sees no mat" if mats else ""), file=sys.stderr)
                warned = True
            if mats:
                (seen, bearing, distance, which, normal), dark_mat, keys = pose.saw_mats(
                    [(b, d) for b, d, _ in detected], hidden=dark, now=now - start, new=moving)
                for key in keys if plates else ():
                    plates.meet(key, now - start)
            else:
                seen, bearing, distance, which, normal = pose.saw(tags, hidden=dark)
            lit = [(i, at + dock_out * np.array([math.cos(f), math.sin(f)])) for i, (_, at, f) in pose.tags.items()
                   if i not in dark and i in pose.charged_by()]
            on, near = min(((i, float(np.linalg.norm(pose.where()[0] - p))) for i, p in lit), key=lambda x: x[1],
                           default=(None, math.inf))
            was = charging
            charging = asleep and since >= delay and near < pad
            if charging:
                amount = world2d.DECIDE / charge if energy else min(world2d.DECIDE / charge, 1.0 - battery)
                battery = min(1.0, battery + (plates.take(on, amount) if plates else amount))
            o = dict(time=now - start, vanishes=False, dock_out=dock_out, reading=np.array([reading]),
                     battery=np.array([battery]), seen=np.array([seen]), bearing=np.array([bearing]),
                     distance=np.array([distance]), which=np.array([which]), normal=normal[None],
                     temperature=np.array([forage2d.sensed(temperature, heat)]), overheated=np.array([overheated]),
                     alive=np.array([True]), pos=pose.pos[None].copy(), heading=np.array([pose.heading]),
                     asleep=np.array([float(asleep or getting_up > 0)]), charging=np.array([float(charging)]),
                     docked=np.array([False]),  # no contact to sense: the charge is counted from the believed place
                     frame_fresh=np.array([frame_fresh]), sonar_fresh=np.array([sonar_fresh]),
                     frame_age=np.array([sensed["frame_age"] if frame_fresh and jpeg is not None else np.inf]),
                     stalled=np.array([stalled]),
                     **({} if walls is None else {"walls": walls[None], "walls_near": eyes.near}),
                     **(dict(mat_seen=np.array([dark_mat[0]]), mat_bearing=np.array([dark_mat[1]]),
                             mat_distance=np.array([dark_mat[2]]), mat_which=np.array([dark_mat[3]]))
                        if forage2d.MATS_DARK else {}))
            decision_pos, decision_heading = pose.pos.copy(), pose.heading
            decided = brain(o)[0]
            if brain.memory.mat_slam is not None:
                if mats:
                    pose.link(keys, brain.memory.mat_slam)
                pose.believe(brain.memory.mat_slam, brain.memory)
            wish = len(decided) > 3 and decided[3] > 0
            lying_down = not asleep and getting_up <= 0 and wish
            rising = asleep and not wish
            since = world2d.DECIDE if lying_down else since + world2d.DECIDE
            getting_up = forage2d.WAKE if rising else max(getting_up - world2d.DECIDE, 0.0)
            if rising or sensed["lying"] and not lie:
                getting_up = max(getting_up, world2d.DECIDE)  # until the body says it stands
            asleep = (asleep or lying_down) and not rising
            walking = command
            command = np.array(decided[:3], float)
            if asleep or getting_up > 0 or overheated or args.still:
                command[:] = 0.0
            lie = asleep or overheated
            told = body.tell(command, lie)  # at once: the next tell's dt walks this command, as the flat world acts on a decision
            # While the brain thought (seconds when numba compiles), the body still walked the last command.
            sent = time.time()
            belief = slam_record(brain.memory.mat_slam, pose)
            if moving and not (stalled and args.stall != "off"):
                pose.walked(walking, heading, told["heading"] - heading0, sent - now, sent - start)
            last = sent
            # A sub-mm difference can put a return in the next map cell and change the path (exp297, B6).
            record = dict(time=round(now - start, 2), wall=round(now, 3), robot_time=sensed["time"],
                          robot_clock=sensed.get("clock"), pos=decision_pos.tolist(),
                          heading=decision_heading, sent_time=round(sent - start, 3),
                          sent_pos=np.round(pose.pos, 3).tolist(), sent_heading=round(pose.heading, 4),
                          reading=reading, tags=sensed["tags"],
                          frame_fresh=frame_fresh, sonar_fresh=sonar_fresh,
                          seen=bool(seen), bearing=round(bearing, 4), distance=round(distance, 3), which=int(which),
                          map={str(i): [k, np.round(at, 3).tolist(), round(f, 3)] for i, (k, at, f) in pose.tags.items()},
                          battery=round(battery, 4), temperature=round(temperature, 2), overheated=overheated,
                          asleep=asleep, getting_up=getting_up, charging=charging, plate=round(near, 3),
                          decided=np.round(decided, 3).tolist(), command=command.round(3).tolist(), lie=lie,
                          lying=sensed["lying"], meal=charging and not was,
                          stock={str(i): round(s, 4) for i, s in plates.stock.items()} if plates else None,
                          dark=sorted(dark), walls=None if walls is None else np.round(walls, 3).tolist(),
                          frames=sensed.get("frames"), hits=sensed.get("hits"),
                          mats=[[round(b, 4), round(d, 3), round(s, 2)] for b, d, s in detected] if mats else None,
                          dark_mat=int(dark_mat[3]) if mats else None,
                          candidates=None if not mats else
                          [[c, np.round(at, 3).tolist()] for c, at in brain.memory.mat_slam.pending(0)]
                          if brain.memory.mat_slam is not None else
                          [[len(c[0]), np.round(np.mean(c[0], 0), 3).tolist()] for c in pose.candidates],
                          marks={str(key): k for key, k in pose.marks.items()} if pose.marks else None,
                          frame=saved, frame_age=sensed.get("frame_age"), stalled=stalled,
                          pitch_spread=sensed.get("pitch_spread"), **belief)
            if args.one_approach and getattr(brain, "local", None) is not None:
                record["steered"] = int(brain.steered[0])
                record["local"] = brain.local.point[0].tolist() if brain.local.valid[0] else None
            if args.one_approach and world.get("teach") and getattr(brain, "guard", None) is not None:
                record["proposed"] = brain.taught[0, :3].tolist()
            out.write(json.dumps(record, default=lambda v: v.item()) + "\n")
            out.flush()
            found_mats = (" ".join(f"mat {d:.2f}m {math.degrees(b):+.0f}°" for b, d, _ in detected) or "no mat") + " " \
                if mats else ""
            print(f"{record['time']:6.1f}s pos ({decision_pos[0]:+.2f},{decision_pos[1]:+.2f}) "
                  f"head {math.degrees(decision_heading):+6.1f} bat {battery:.3f} T {temperature:4.1f} "
                  f"{'SEEN %d %.2fm %+.0f°' % (which, distance, math.degrees(bearing)) if seen else '-':>18} "
                  f"{found_mats}plate {near:.2f}{' DARK %d' % len(dark) if dark else ''} {'ASLEEP' if asleep else ''}"
                  f"{' CHARGING' if charging else ''}{' STALL' if stalled else ''} "
                  f"{'' if walls is None else 'walls ' + ' '.join(f'{w:.1f}' for w in walls) + ' '}"
                  f"cmd {np.round(command, 2).tolist()} wish {decided[3] if len(decided) > 3 else 0:+.2f}", flush=True)
            if args.one_approach and lie:
                break
    except ApproachStopped as e:
        print("body stopped:", e, flush=True)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        print(f"awake {awake / 60:.2f} min of {(time.time() - start) / 60:.2f}, battery {battery:.3f}")
        try:
            body.tell(np.zeros(3), lie=True, end=True)
        except (OSError, json.JSONDecodeError, ApproachStopped):
            pass
        out.close()


if __name__ == "__main__":
    main()
