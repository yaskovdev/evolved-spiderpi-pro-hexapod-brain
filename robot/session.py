#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: a session of tests, step by step, on one battery (about 30 minutes). Each step says how to set
the robot up, waits for Enter, runs and saves its data into sessions/<date-time>/ (the sonar's readings in
sonar_probe.json, each walk in <step>.json, everything printed in session.log, notes in notes.txt). Before each step
that moves the servos it reads the battery.

    python3 session.py [--forage | --heat | --ranges | --tags | --mat | --stall] [--from STEP] [--only STEP,STEP] [--list] [--sim]

With --forage the steps are the foraging session's instead (the camera and the forager, issue #8): two AprilTags
(tag36h11, the black square 16 cm, printed) on walls of the arena, their centres 10-15 cm above the floor. With --heat,
the servos' heating and cooling (heat_test.py), for the fatigue drive: about 16 minutes on its own. With --ranges, the
claw camera as a range finder as the brain would get it (forage2d's camera walls, issue #48): it films 4 s treading in
place at measured distances from walls and things, and walking; robot/camera_ranges.py compares the rays with the
truth on the Mac. With --tags, how far and how slantwise the claw camera reads a tag (forage2d's REACH and SLANT, wiki
experiment 173): it films 4 s treading in place at measured distances and angles off a tag's face, and walking to it;
robot/tag_reach.py reads the films on the Mac. robot/print_tag.py makes the tag's page to print (A4, 16 cm). With
--mat, how far and how wide of the heading the claw camera sees a charging mat on the floor (chargers without tags):
the same films at measured distances and bearings from the mat, lit, dimmed and dark, walking to it and turning by it.
With --stall, what tells a stall from a walk (wiki Plan 28): the same films treading in place, walking in the open and
pushing against a wall and a chair, twice each.

At each step: Enter runs it, s skips it, q quits. After it: Enter goes on, r repeats it, n adds a note (e.g. what was
measured with a tape). With --sim it runs on the Mac against the MuJoCo model (robot/sim_robot.py), to check the
session. Copy the session's folder back into robot/captures/ and run robot/session_report.py on it. The steps and why
are on the wiki page "Robot sessions".
"""
import argparse
import math
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# On the robot the gaits sit next to the scripts (deploy.sh); on the Mac, in the repository.
GAITS = os.path.join(HERE, "gaits") if os.path.isdir(os.path.join(HERE, "gaits")) else os.path.join(HERE, "..", "gaits")
OMNI, WANDER = os.path.join(GAITS, "omni5.npz"), os.path.join(GAITS, "wander1.npz")
# Evolved with a different sonar and speeds in every episode (world2d --robust): a check whether that helps on the robot.
WANDER2 = os.path.join(GAITS, "wander2.npz")
# The same, evolved again at omni3's speeds measured on the robot (robot session 0).
WANDER3 = os.path.join(GAITS, "wander3.npz")
LOW = 11.3


def still(name, distance, angle, target, setup):
    return name, setup, ["sonar_probe.py", "still", str(distance), str(angle), target], False


def walk(name, seconds, setup, *options):
    return name, setup, ["walk_brain.py", OMNI, str(seconds), "sonar", *options, f"out={name}.json"], True


LYING = "The robot lies with its servos released (as after any walk). "


def temps(name, setup):
    return name, setup, ["servo_temps.py", name], False


STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    ("sonar-rate", LYING + "Anywhere.", ["sonar_probe.py", "rate", "5"], False),
    ("think", LYING + "Facing open space. For 20 s move a hand or a box in front of the sensor: at 2 m, 1 m, 0.3 m, "
              "then away. Watch the commands change.",
     ["wander_robot.py", WANDER, OMNI, "20", "think"], False),
    *[still(f"wall-{d}", d, 0, "wall", LYING + f"Facing a flat wall squarely, the sensor's front {d} m from it.")
      for d in (0.05, 0.1, 0.2, 0.3, 0.5, 1, 1.5, 2, 3)],
    still("open", 9, 0, "open",
          LYING + "Facing the longest open direction of the room (nothing within 4 m if possible)."),
    *[still(f"wall-1-at-{a}", 1, a, "wall", LYING + f"1 m from the wall, turned {a}° from facing it squarely.")
      for a in (20, 40, 60)],
    *[still(f"pole-{d}-at-{a}", d, a, "pole", LYING + f"Facing squarely a thin pole (a chair leg, a broom) {d} m away, "
            f"moved sideways so that it is {a}° off the sensor's axis "
            f"({100 * d * math.tan(math.radians(a)):.0f} cm sideways).")
      for d, a in ((1, 0), (1, 10), (1, 20), (2, 0), (2, 10))],
    still("bucket-0.5", 0.5, 0, "bucket", LYING + "A bucket or a ball (10–35 cm across) 0.5 m ahead."),
    still("soft-1", 1, 0, "soft", LYING + "Something soft 1 m ahead: a sofa, a curtain or a person."),
    walk("tread-wall-1", 10, "Facing a wall squarely, 1 m from it. It stands up and treads in place for 10 s "
                             "(the sonar while the body moves).", "ahead=0"),
    walk("forward-to-wall", 10, "Facing a wall squarely, 2.5 m from it. It walks forward for 10 s, about 2 m (the real "
                                "speed forward, from the sonar).", "ahead=1"),
    walk("back-from-wall", 10, "Facing a wall squarely, 0.5 m from it. It walks back for 10 s, about 1.7 m.",
         "ahead=-1"),
    walk("turn-left", 8, "In the open. It turns left in place for 8 s (the real turn rate, from the gyro).",
         "ahead=0", "turn=1"),
    walk("turn-right", 8, "In the open. It turns right in place for 8 s.", "ahead=0", "turn=-1"),
    walk("sideways-left", 8, "In the open, a mark on the floor at the middle of its body. It walks left for 8 s, about "
                             "70 cm. Afterwards measure how far it went (n: a note).", "ahead=0", "aside=1"),
    *[(f"wander-{i}", "In an arena: walls and boxes, or a corner of the room fenced with boxes, the robot at least "
                      "0.8 m from anything. It wanders for 60 s on its own; film it. Ctrl-C stops it if it gets "
                      "stuck or climbs something." + note,
       ["wander_robot.py", brain, OMNI, "60", f"out=wander-{i}.json"], True)
      for i, brain, note in ((1, WANDER, ""),
                              (2, WANDER2, " This time the brain is wander2, evolved for a robot unlike the model."),
                              (3, WANDER3, " This time the brain is wander3: as wander2, at the real speeds."))],
    temps("temps-after-walks", LYING + "Right after the last walk: how much the walks heated the servos."),
    temps("temps-rest", LYING + "After 3 minutes lying with the servos released: how fast they cool."),
]
FORAGE = os.path.join(GAITS, "forage2.npz")
FORAGE_STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    ("tag-camera", LYING + "For 30 s hold a tag facing the camera squarely at 0.5 m, 1 m and 2 m straight ahead, then "
                   "1 m ahead and 0.4 m to the left (22°), each for a few seconds. Note what it printed against the "
                   "truth (n): it calibrates fov= and size=.",
     ["tag_camera.py", "30"], False),
    ("forage-think", LYING + "Facing open space. For 30 s show it a tag: far, then within 0.5 m for over 3 s (it eats: "
                     "the battery goes back to 1), then the same tag again (ignored: it has to regrow).",
     ["forage_robot.py", FORAGE, OMNI, "30", "think"], False),
    *[(f"forage-{i}", "In the arena with the two tags on its walls, the robot in the middle, facing away from both. "
                      "It forages for 120 s on its own, starting with the battery at 0.8 (walking it would last about 65 s "
                      "without eating); film it. Ctrl-C stops it if it gets stuck or climbs something.",
       ["forage_robot.py", FORAGE, OMNI, "120", f"out=forage-{i}.json"], True)
      for i in (1, 2)],
    temps("temps-after-walks", LYING + "Right after the last walk: how much the walks heated the servos."),
]
HEAT_STEPS = [
    ("heat", "On a clear patch of floor, at least 0.5 m from anything; note the room's temperature (n). It walks 10 "
             "minutes turning in place, left and right in turn, reading the servos' temperatures every minute, then "
             "lies 5 minutes cooling.",
     ["heat_test.py", OMNI, "walk=10", "rest=5"], True),
]
# The arm where the camera sees the floor ahead (the simulation's WALL_NEAR and eyes_video's h and pitch were measured
# with it, robot session of 2026-12-13).
CAMERA_POSE = "550:91:450"


def film(name, setup, seconds=4, turn=0, ahead=0, exposure="auto", stop_at=None):
    return name, setup, ["camera_probe.py", "film", OMNI, str(seconds), CAMERA_POSE, f"turn={turn}", f"ahead={ahead}",
                         f"exposure={exposure}", *([f"stop_at={stop_at}"] if stop_at is not None else []),
                         f"out={name}.npz"], True


SONAR_FRONT = "the sonar's front (the two round eyes on the head)"
RANGES_STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    *[film(f"wall-{d}", LYING + f"Facing a flat plain wall squarely, {SONAR_FRONT} {d} m from it, plain floor between. "
                                f"It stands up, raises the claw and treads in place for 4 s.")
      for d in (0.5, 0.75, 1, 1.5, 2, 2.5)],
    *[film(f"wall-1-at-{a}", LYING + f"{SONAR_FRONT.capitalize()} 1 m from a flat wall (straight across to it), turned "
                                     f"{a}° to the left from facing it squarely (the wall nearer on the right).")
      for a in (30,)],
    film("box-1", LYING + f"A cardboard box (or another thing coloured like the floor) on the floor straight ahead, "
                          f"its front 1 m from {SONAR_FRONT}, nothing else within 2.5 m. Note (n) its width and "
                          f"colour."),
    film("door-1", LYING + f"A closed wooden door straight ahead, {SONAR_FRONT} 1 m from it."),
    film("sofa-1", LYING + f"A sofa or a cupboard on legs (floor seen under it) straight ahead, {SONAR_FRONT} 1 m from "
                           f"its front. Note (n) how high its bottom is above the floor."),
    film("chair-1", LYING + f"A chair straight ahead, {SONAR_FRONT} 1 m from its nearest legs."),
    film("open", LYING + "Facing the longest open direction of the room (nothing within 2.5 m if possible). Note (n) "
                         "how far the nearest thing ahead is."),
    film("dim-1", LYING + f"As wall-1 (a flat wall, {SONAR_FRONT} 1 m from it) with the room's light dimmed: one lamp "
                          f"off, or the farthest one on only."),
    film("walk-to-wall", LYING + f"Lights back on. Facing a wall squarely, {SONAR_FRONT} 2.5 m from it, plain floor "
                                 f"between. It walks forward 15 s and stops by the sonar at 0.4 m.", 15, 0, 1),
    film("turn-room", LYING + "In the middle of the room. It turns left in place for 12 s, about one full turn: every "
                              "kind of wall and thing the room has.", 12, 1, 0),
    temps("temps-end", LYING + "Right after the last film: how much they heated the servos."),
]
# How far and how slantwise the camera reads a tag (forage2d's REACH and SLANT, assumed so far: wiki experiment 173),
# filmed as the brain reads it (the arm at CAMERA_POSE, treading in place, the exposure body_server.py's) and read by
# robot/tag_reach.py.
TAG = "A printed tag (tag36h11, the black square 16 cm across) on a plain wall, its centre 10-15 cm above the floor. "
LIT = "The room lit as usual. "
TAG_EXPOSURE = 100


def tag_film(d, a, suffix="", setup=LIT, exposure=TAG_EXPOSURE):
    along, out = d * math.sin(math.radians(a)), d * math.cos(math.radians(a))
    where = f"{out:.2f} m out from the wall and {along:.2f} m along it (a tape for both)" if a else "straight out"
    return film(f"tag-{d}-at-{a}{suffix}", LYING + TAG + f"The robot faces the tag, {SONAR_FRONT} {d} m from it and "
                f"{a}° off its face: {where}. {setup}It stands up, raises the claw and treads in place for 4 s.",
                exposure=exposure)


TAGS_STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    *[tag_film(d, a, setup=LIT + ("If the room is too small, s skips it. " if d > 4 else ""))
      for a, ds in ((0, (1, 2, 3, 4, 5)), (45, (2, 3, 4)), (60, (1, 2, 3)), (75, (1, 2))) for d in ds],
    tag_film(3, 0, "-auto", LIT + "The camera's own exposure (the other films', as the brain reads: 10 ms). ",
             exposure="auto"),
    tag_film(3, 0, "-dim", "The room's light dimmed: one lamp off, or the farthest one on only. "),
    film("walk-to-tag", LYING + TAG + f"Lights back on. The robot faces the tag squarely, {SONAR_FRONT} 4 m from it "
                                      f"(less if the room is smaller: note it, n). It walks forward 25 s and stops by "
                                      f"the sonar at 0.4 m.", 25, 0, 1, TAG_EXPOSURE),
    film("walk-to-tag-at-60", LYING + TAG + LIT + f"The robot faces the tag, {SONAR_FRONT} 3 m from it and 60° off "
                                                  f"its face: 1.50 m out from the wall and 2.60 m along it. It walks "
                                                  f"forward 12 s towards the tag.", 12, 0, 1, TAG_EXPOSURE),
    temps("temps-end", LYING + "Right after the last film: how much they heated the servos."),
]


# How far and how wide of the heading the claw camera sees a charging mat on the floor (chargers without tags: the
# prototype belly mat, foil with a printed ring Ø80-120 mm, 28 cm square), filmed as the brain looks (the arm at
# CAMERA_POSE, treading in place, the exposure body_server.py's).
MAT = "The mat flat on the usual floor, nothing else on the floor within 1 m of it. "


def mat_film(d, a=0, suffix="", setup=LIT, exposure=TAG_EXPOSURE):
    aside = f", the robot turned {a}° to the right of facing it (the mat on its left)" if a else ", facing it"
    return film(f"mat-{d}{f'-at-{a}' if a else ''}{suffix}", LYING + MAT + f"{SONAR_FRONT.capitalize()} {d} m from "
                f"the mat's centre{aside}. {setup}It stands up, raises the claw and treads in place for 4 s.",
                exposure=exposure)


MAT_STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    *[mat_film(d) for d in (0.5, 1, 1.5, 2, 2.5, 3, 4)],
    *[mat_film(1.5, a) for a in (20, 30)],
    mat_film(1.5, suffix="-auto", setup=LIT + "The camera's own exposure (the other films', as the brain reads: 10 ms). ",
             exposure="auto"),
    mat_film(1.5, suffix="-dim", setup="The room's light dimmed: one lamp off, or the farthest one on only. "),
    mat_film(1, suffix="-dark", setup="The room dark: every light off (as at night). "),
    mat_film(1, suffix="-dark-auto", setup="The room dark, the camera's own exposure. ", exposure="auto"),
    film("walk-to-mat", LYING + MAT + f"Lights back on. The robot faces the mat squarely, {SONAR_FRONT} 3 m from its "
                                      f"centre. It walks forward 15 s (about 2.2 m) towards it.", 15, 0, 1,
         TAG_EXPOSURE),
    film("turn-mat", LYING + MAT + LIT + f"{SONAR_FRONT.capitalize()} 1.5 m from the mat's centre. It turns left in "
                                         f"place for 12 s, about one full turn: the mat at every bearing.", 12, 1, 0,
         TAG_EXPOSURE),
    temps("temps-end", LYING + "Right after the last film: how much they heated the servos."),
]


MINUTES = {"camera_probe.py": 0.7, "heat_test.py": 16, "sonar_probe.py": 0.5, "wander_robot.py": 1.5,
           "walk_brain.py": 0.7, "tag_camera.py": 0.7, "forage_robot.py": 2.5, "servo_temps.py": 0.2}


def run(args, out, log, sim):
    script = os.path.join(HERE, args[0])
    if sim and args[0] in ("tag_camera.py", "camera_probe.py"):
        print("(no camera in the simulation)")
        return 0
    forage = ["--forage"] if args[0] == "forage_robot.py" else []
    command = ([sys.executable, os.path.join(HERE, "sim_robot.py"), *forage, script] if sim else
               ["python3", script]) + args[1:]
    process = subprocess.Popen(command, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env={**os.environ, "PYTHONPATH": os.path.join(HERE, "..") if sim else HERE})
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
    except KeyboardInterrupt:
        # The script gets the Ctrl-C too, stops and lies down; wait for it.
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
    log.flush()
    return process.wait()


def battery(out, log, sim):
    run(["shutdown.py", "battery"], out, log, sim)
    text = open(os.path.join(out, "session.log")).read().rsplit("battery: ", 1)[-1]
    try:
        return float(text.split()[0])
    except ValueError:
        return None


def health(board, label):
    """Before and after a bounded return, with the legs unloaded. Keep missing channels explicit."""
    import battery_session
    import servo_temps
    import shutdown
    record = dict(label=label, time=time.time(), battery=shutdown.battery(board),
                  temp={s: servo_temps.read(board, s) for s in servo_temps.SERVOS},
                  vin={s: battery_session.servo_vin(board, s) for s in servo_temps.SERVOS})
    with open("health.jsonl", "a") as f:
        print(json.dumps(record), file=f)
    temps = [v for v in record["temp"].values() if v is not None]
    print(label, "V", record["battery"], "max C", max(temps, default=None),
          "temps", len(temps), "VIN", sum(v is not None for v in record["vin"].values()), flush=True)
    return record


def ready(record):
    return (record["battery"] is not None and record["battery"] > 11.3 and
            len(record["temp"]) == 23 and record["temp"].keys() == record["vin"].keys() and
            all(t is not None and 0 < t < 60 for t in record["temp"].values()) and
            all(v is not None and v > 11100 for v in record["vin"].values()))


class ReturnLimit:
    """Single walk. The Pi ends it even if the network or controller stops."""

    def __init__(self, seconds):
        if not 0 < seconds <= 25:
            raise ValueError("limit must be in (0, 25] seconds")
        self.seconds = seconds
        self.supply = []
        self.last_voltage = self.started = time.monotonic()
        self.status = None

    def check(self, voltage, age, forward, echo, stalled):
        now = time.monotonic()
        if voltage:
            self.supply.append((time.time(), voltage))
            self.last_voltage = now
            if voltage <= 11100:
                return "battery"
        if now - self.last_voltage > 2.:
            return "no voltage"
        if now - self.started >= self.seconds:
            return "time"
        if age > 1.6:
            return "link"
        if stalled:
            return "stall"
        if forward > 0 and echo is not None and 0 < echo < 0.25:
            return "near echo"
        return None


# A stall is not a walk (wiki Plan 28, issue #66): what tells, without the pose, that the legs walk but the body does
# not move. Each film has the claw camera's frames, the IMU and the servos 25 times a second and the sonar 5 times;
# the overhead camera films it all on the Mac for the truth. stop_at=0: it does not stop by the sonar, it pushes.
STALL = "It walks forward 8 s and does not stop by the sonar. "
STALL_STEPS = [
    temps("temps-start", LYING + "Before anything: the servos' temperatures at rest."),
    *[step for i in (1, 2) for step in (
        film(f"tread-{i}", LYING + "In the open, nothing within 1 m ahead. It treads in place 8 s: the legs walk, the "
                                   "body stays (a stall's look-alike).", 8, 0, 0, stop_at=0),
        film(f"open-{i}", LYING + f"In the open, nothing within 2 m ahead. {STALL}It walks, about 1.6 m.", 8, 0, 1,
             stop_at=0),
        film(f"wall-{i}", LYING + f"Facing a flat wall squarely, {SONAR_FRONT} 0.25 m from it. {STALL}It reaches the "
                                  f"wall in about 1.5 s, then pushes against it.", 8, 0, 1, stop_at=0),
        film(f"chair-{i}", LYING + f"Facing a chair, {SONAR_FRONT} 0.25 m from its nearest leg, the leg in front of "
                                   f"the head. {STALL}It catches on the legs and pushes.", 8, 0, 1, stop_at=0))],
    temps("temps-end", LYING + "Right after the last film: how much the pushing heated the servos."),
]


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return ""
    except KeyboardInterrupt:
        return "q"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start")
    parser.add_argument("--only")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--forage", action="store_true")
    parser.add_argument("--heat", action="store_true")
    parser.add_argument("--ranges", action="store_true")
    parser.add_argument("--tags", action="store_true")
    parser.add_argument("--mat", action="store_true")
    parser.add_argument("--stall", action="store_true")
    args = parser.parse_args()
    steps = (FORAGE_STEPS if args.forage else HEAT_STEPS if args.heat else RANGES_STEPS if args.ranges else
             TAGS_STEPS if args.tags else MAT_STEPS if args.mat else STALL_STEPS if args.stall else STEPS)
    if args.start:
        steps = steps[[s[0] for s in steps].index(args.start):]
    if args.only:
        steps = [s for s in steps if s[0] in args.only.split(",")]
    total = sum(MINUTES[s[2][0]] for s in steps)
    if args.list:
        for name, setup, command, servos in steps:
            print(f"{name:18} {'servos ' if servos else ''}{setup}")
    print(f"{len(steps)} steps, about {total:.0f} minutes")
    if args.list:
        return

    out = os.path.join(HERE, "sessions", time.strftime("%Y%m%d-%H%M"))
    os.makedirs(out, exist_ok=True)
    print("saving into", out)
    if not args.sim:
        subprocess.run(["sudo", "systemctl", "stop", "spiderpi"])
    with open(os.path.join(out, "session.log"), "a") as log, open(os.path.join(out, "notes.txt"), "a") as notes:
        i = 0
        while i < len(steps):
            name, setup, command, servos = steps[i]
            print(f"\n== {i + 1}/{len(steps)} {name}: {setup}")
            if servos:
                volts = battery(out, log, args.sim)
                if volts is not None and volts < LOW:
                    print(f"The battery is low ({volts:.2f} V): charge it, or go on at your own risk.")
            answer = ask("Enter: run, s: skip, q: quit > ")
            if answer == "q":
                break
            if answer == "s":
                i += 1
                continue
            log.write(f"\n== {name} {time.strftime('%H:%M:%S')}: {' '.join(command)}\n")
            code = run(command, out, log, args.sim)
            if code:
                print(f"(exit code {code})")
            while True:
                answer = ask("Enter: next, r: repeat, n: note > ")
                if answer == "n":
                    notes.write(f"{name}: {input('note: ')}\n")
                    notes.flush()
                    continue
                break
            if answer != "r":
                i += 1
    print("\nDone. Copy", out, "back, and switch the robot off: python3 shutdown.py")


if __name__ == "__main__":
    main()
