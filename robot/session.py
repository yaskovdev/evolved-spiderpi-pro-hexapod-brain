#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: a session of tests, step by step, on one battery (about 30 minutes). Each step says how to set
the robot up, waits for Enter, runs and saves its data into sessions/<date-time>/ (the sonar's readings in
sonar_probe.json, each walk in <step>.json, everything printed in session.log, notes in notes.txt). Before each step
that moves the servos it reads the battery.

    python3 session.py [--from STEP] [--only STEP,STEP] [--list] [--sim]

At each step: Enter runs it, s skips it, q quits. After it: Enter goes on, r repeats it, n adds a note (e.g. what was
measured with a tape). With --sim it runs on the Mac against the MuJoCo model (robot/sim_robot.py), to check the
session. Copy the session's folder back into robot/captures/ and run robot/session_report.py on it. The steps and why
are on the wiki page "Robot sessions".
"""
import argparse
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# On the robot the gaits sit next to the scripts (deploy.sh); on the Mac, in the repository.
GAITS = os.path.join(HERE, "gaits") if os.path.isdir(os.path.join(HERE, "gaits")) else os.path.join(HERE, "..", "gaits")
OMNI, WANDER = os.path.join(GAITS, "omni3.npz"), os.path.join(GAITS, "wander1.npz")
# Evolved with a different sonar and speeds in every episode (world2d --robust): a check whether that helps on the robot.
WANDER2 = os.path.join(GAITS, "wander2.npz")
LOW = 11.3


def still(name, distance, angle, target, setup):
    return name, setup, ["sonar_probe.py", "still", str(distance), str(angle), target], False


def walk(name, seconds, setup, *options):
    return name, setup, ["walk_brain.py", OMNI, str(seconds), "sonar", *options, f"out={name}.json"], True


LYING = "The robot lies with its servos released (as after any walk). "
STEPS = [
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
                      "stuck or climbs something." + (" This time the brain is wander2, evolved for a robot unlike the model." if
                                                     brain == WANDER2 else ""),
       ["wander_robot.py", brain, OMNI, "60", f"out=wander-{i}.json"], True)
      for i, brain in ((1, WANDER), (2, WANDER), (3, WANDER2))],
]
MINUTES = {"sonar_probe.py": 0.5, "wander_robot.py": 1.5, "walk_brain.py": 0.7}


def run(args, out, log, sim):
    script = os.path.join(HERE, args[0])
    command = ([sys.executable, os.path.join(HERE, "sim_robot.py"), script] if sim else ["python3", script]) + args[1:]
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
    args = parser.parse_args()
    steps = STEPS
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
