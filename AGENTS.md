# Instructions for agents

## The aim

The robot is to become a continuous evolutionary experiment: it is to live on a bench power supply (no battery wear),
watched by the agent, which closes the loop on its own: runs brains on the real robot, compares what it did with the
model (captures, IMU, an overhead camera), refits the model, evolves on in simulation (the home PC's GPU) and, where the
model is not enough, on the robot itself. The goal (the wiki's Goals and plan) is an artificial animal that lives in a
room on its own (the target is a rat, an insect the step on the way): it looks after itself (charge, heat), makes the room its territory (explores, remembers, forms
habits), adapts when the room changes, and reacts to the living. It is measured by how many days it lives without
help, by the tests of change (the wiki's Experiments) and by whether an observer reads it as an animal. We use the
best brains that current research and the available computing power allow.

## The task now and how to tell progress

A summary of [task-and-progress.md](https://github.com/yaskovdev/adaptive-hexapod-brain-architecture/blob/master/task-and-progress.md)
(Russian; the owner's, it wins where they differ; change both together). It governs what to run next.

- Task: the robot lives on its own in a flat in MuJoCo: starts at 10 to 30 % charge, finds the mats (not all seen at
  first), rests on them (a belly touch counts), avoids walls, furniture and chair legs, with the battery measured on
  the robot (treading about 40 min, walking forward 1.35 times treading, lying 0.11 of it; full from empty in about
  3 h), mats with a limited stock that refills, noisy sensors and small mats. Energy over the battery's capacity is
  offspring.
- Mats: one rule in training and test flats, as a person would lay them: a mat per 20 m² of rooms (balconies out),
  rounded up, at least 2; anywhere on the floor the robot can lie on; 1.5 m apart and out of each other's direct
  sight; no floor the robot can reach farther than 8 m of way from one. A chair may stand between. Stock and refill
  are the task's own, set once before the baseline (one mat is not enough even lying, a full one empties in about an
  hour lying on it, two are enough for a brain that knows where they are) and pinned. Mats do not move, appear or
  vanish.
- Fixed: physics, the robot's firmware, gait, sensors and their measured noise. Only the brain changes. Learn
  anywhere; only MuJoCo judges.
- Measure: one number, net energy over a life in batteries (offspring included) less the contacts' price, fixed on
  1.01.2027: a blow (a contact starting at 0.05 m/s or more towards the obstacle; contacts less than 1 s apart are
  one contact and one blow) costs 1 battery whatever its speed; a second of contact awake costs twice the drain of
  walking forward at full speed in the same world (about 0.0011 a second), on top of that drain. Only MuJoCo's
  contacts count (all the task's obstacles, chairs' legs too, are in MuJoCo), not closeness. The judged brain sees
  only the robot's sensors; more knowledge (mats, true pose, map) is for ceiling analysis only. Prices may change
  freely in training, never in the judge.
- Flats: two sets, both furnished alike (wardrobes, sofas and beds, tables and chairs on legs; furniture stays put a
  life, chairs drawn anew each arena): training (`worlds/flat.json`, `worlds/train`) and test (`worlds/test`, other
  floor plans), never trained, tuned or filmed on, brains run there only for a verdict, each attempt recorded (after
  three failed, the owner decides). Decisions only on the training flats. Validation: the training flats' arenas
  from seed 3000000, only measured (no training, tuning or films), for the progress chart and control checks. Films
  and failure analysis on the training arenas. Against `still` and `lie`.
- Noise and the ratchet: a change is compared with the best system paired, on the same arenas (new for each
  comparison; pairs within a flat and world), and goes in only if the 95 % interval of the difference is above 0
  and deaths are not significantly more (significantly fewer deaths with the measure not significantly lower is
  accepted too); the number of arenas is set before the run so that the smallest effect worth having is at least
  2.8 SE (80 % power). The SD from a pilot on the pinned judge (exp465, old prices: SD of a paired difference about
  1.84 a 2 h life, 0.3 needs about 300 pairs, 0.1 about 2650). If the pairs needed exceed the machine time, no run.
  Every 5 accepted changes the best system is compared with the one 5 changes back on new arenas.
- Episodes of 2 h to iterate (an experiment with a change: minutes to a couple of hours on pc1 and pc2), a week for
  the verdict (16 arenas a flat and world, about a day), run rarely, by steps: on 2 h lives on validation, in every
  flat and world the measure's 95 % lower bound above 0 and no death, blows a day pooled over all flats and worlds
  (all blows over all time lived) at most 1; then a week on validation; if "solved" holds there, a verdict attempt
  on the test. Solved: on the test flats over a week, in every flat and world apart, each with all its 16 arenas:
  no death, the 95 % interval of net energy above 0, the exact one-sided 95 % Poisson upper bound of blows a day
  (pooled over the cell's lives) at most 1. Never declared on 2 h lives.
- The judge is pinned below; changing it starts a new baseline (the best system measured again before any
  comparison).
- Each cycle: build the whole system first, then break down the best system's failures by cause, each cause priced
  in the measure (energy it costs, not a share of deaths), and work only on the largest; before improving a
  component, swap in a perfect one (ceiling analysis). Write down how far a change will move the measure, in its
  units, before running it; no run without that. A change is judged only by the measure on the whole system:
  single scenes and their counts (hits, contacts on a scene) are diagnosis, never grounds to accept a change. One
  change at a time: the next starts only once the last is measured and accepted or dropped; a diagnostic run only
  with the decision it will take written down. Ideas off the largest cause go to issues, not experiments. Standard
  parts get a standard method from the literature; search inside a component is an optimizer's job (RL,
  evolution), not hand rules.
- Track it on the wiki's Measure page: a row a change measured by the ratchet (expected, actual with its interval,
  accepted, rejected or undetermined); at its top the series' state (the pinned version, the limit and checkpoints,
  the budgets left with a log of their spending, the next allowed action), where a new session carries on.
- Stuck: 5 changes in a row measured and not accepted (diagnosis not counted), or a day without a change measured:
  change the approach (the literature or an optimizer instead of another patch), redo the failure breakdown and
  tell the owner.
- From experiment 465 on each entry has **Cause.** (the failure cause it attacks and its share) and **Measure.**
  (the measure before, expected and, when done, after), checked by `spider.wiki_check`.
- Where the rest of this file differs (an experiment for every idea, robot sessions, a film for every result, busy
  hardware), this section wins: the real robot and films serve the measure's cycle, not the other way round.

### The series' limit (the owner, 1.01.2027)

90 days for everything (the judge, the oracle, the baseline and the series), from 1.01.2027 22:43 to 1.04.2027, pc1
and pc2 whole. At each checkpoint a paired comparison with the baseline (its machine time reserved in advance) and a
report to the owner; a checkpoint not met: stop until the owner decides.

- 8.01: the judge, the oracle and the baseline pinned (preparation at most 7 days).
- 17.01: at least one accepted change, the measure significantly above the baseline.
- 31.01: continue or stop: the measure grows in steps above the noise, and at least one cell that failed the
  baseline's screen passes it; the report forecasts the screen and the week from the pace of accepted changes and
  the ceilings of the causes left.
- 1.03: the screen passed in every cell, the weeks begun.
- 1.04: solved in simulation, or a final report: what is in the way and how much more it needs.

A short status to the owner once a day and at any block: what is closed, what blocks, what is needed from him, what
is done until he answers.

### The judge

Pinned on 1.01.2027; a change here is a new baseline.

- Body: six legs in MuJoCo, gait `gaits/omni5.npz`, `spider.body3d teacher` (`pc/teacher.sh legs`); the sensors by
  the flat world's rules from MuJoCo's pose.
- World: the honest world, `TAGS=mdg0.02f4h0.01w0.00001b0.02ln4_0.08k4u9i0.45p1_10t2.2_0_0.3S`, nominal and robust,
  score's settings (`SCORE` and `JUDGE` in `pc/teacher_flags.sh`) with the prices above: the measured battery
  (`SPIDER_BATTERY=0.07,0.35,0.20,0.11`, `--life 2400`: a touching second 0.001125), `--charge 10800`,
  `--start-charge 0.1 0.3`; mats `--charger-area 20 --foods 2` rounded up, `SPIDER_MAT_COVER=8` (`spider/flat.py`:
  anywhere `flat.MAT_CLEAR`, 0.31 m, clear of the posts, reachable, no floor farther than 8 m of way), each holding
  `--reserve 0.218` and refilling from empty in `--refill 6790 6790` s.
- Flats and arenas: training flats with seeds 2000100 on, validation there from 3000000; test flats `worlds/test`
  (`FLAT=test`).
- Lives: 7200 s to iterate, 604800 s for the verdict.
- Machines: only pc1 and pc2 (they match to the last bit); the Mac differs in the last bit of a sine, and the
  chairs' traps grow that into other lives.
- Code: 1c72bbb (`forage2d.Blows`: a blow the start of a contact at 0.05 m/s or more along its normal, contacts
  less than 1 s apart one blow, at most one a chain, the first hard start; `forage2d.TOUCH` times
  `forage2d.walking_drain` a second touching awake; every post of the flat outside its boxes solid in MuJoCo, no
  margin on six legs; `spider.legs_report`'s verdict only on lives of 604800 s, by the 95 % intervals). c8498ed
  (the world above: battery, charge, start, mats; the posts jutting out of a box solid too; the blows a day pooled,
  the verdict's by Poisson's exact bound, no death and all 16 arenas a cell; validation apart; exp466).

## Priorities

Prefer a walking skeleton over polishing one layer: get every layer working together in its simplest form (the wiki's
Goals and plan; issue #5), then improve the layer that limits it most. The simulation leads and the robot follows: build
the skeleton in the model first and see how far the best brains can take the robot there; the robot runs what the model
shows to be interesting, or what the model needs from it to go on, and closes the gap between the two step by step.
Running dull behaviour on the robot is as dull as it sounds.

Beyond the current stage (above: one fixed kind of flat, mats that stay put), the model's worlds need not be as plain
as the room: several levels, ramps and stairs, varied obstacles, other actors
(prey, rivals, a "person"), an environment that changes, and worlds that grow harder as the brains get better (open-
ended, as in POET, arXiv:1901.01753, and OMNI-EPIC, arXiv:2405.15568). Building such a world for real is worth it only
when the model cannot go on without what the real world would tell it, or when a result in the model is so good that we
want to see it for real.

Keeping the hardware (the Mac, the PC) busy is not a goal in itself: the goal is to move toward the aim as fast as
possible, and every run should answer a question that decides the next step (no filler runs). Idle hardware is a
symptom: either we know what to do and forgot to share the work out between the machines, or we don't know what to do
next. Then compare the aim with where we are: have we reached it, and if not, what next.

Every experiment compares against doing nothing: a robot that stands still (`planner2d score` prints it as `still`).
A behaviour that does not beat standing does not pay, and evolution will find standing instead (experiments 12–13
lost runs to this: a store as long as the episode made waiting the optimum).

New goals go into the world, not into the score (the wiki's Lessons, 29): the judge stays energy kept and deaths, and a
behaviour is wanted by making the world pay for it (plates that move or run dry, doors that close), not by a reward
of its own for novelty, metres or surprise. The means may be hand-made (a teacher's rule), the judge may not; what
energy cannot pay within a life is measured apart (blinded films), not rewarded.

An experiment is written into the wiki's Experiments (Question, Why, Setup and Expected with checkable numbers, marked
planned) as soon as it is thought of, and completed when it has run, so that no idea is lost; one less important, or too
big to start soon, becomes an issue (label `experiment`) instead. When it is done it gets Actual, opening with a verdict
against Expected (met, partly or not, and where it differs), and Lessons.

The wiki's Plan page lists what is being done now, one line an item (an experiment, a tool, a robot session). When an
item ends, its result is applied or dropped (a bug found, or the item no longer relevant), it moves to the page's log
with one line saying why, and the plan is updated: items added or removed. A waiting item may be changed freely; a
running or closed one does not change its meaning: to change one, close it as replaced and open a new item with the
next free number, each pointing to the other. Keep the page current whenever an item starts or ends; it is where the
user sees the plan.

Before planning the next experiments, look through the open issues (`gh issue list`): ideas parked there are easily
forgotten, and one may now be the best next step. Read the wiki's Lessons page (the project's lessons so far: add one
there when it holds beyond a single experiment), the Lessons of the recent experiments in the wiki's Experiments
and the prioritised list in Goals-and-plan ("Methods to try"); update that list when an experiment settles one of its
items. Look also at recent research on the question (arXiv, e.g. open-ended learning, curricula, intrinsic motivation,
recurrent memory), and note what it suggests in Goals-and-plan ("Methods to try", the one place for the literature, each
method with its links and what we found when we tried it) and in the experiment's Why: a method someone has shown to
work beats one we invent.

Every experiment's result gets a film (`spider.film2d`; for planner2d brains in the dock world
`python -m spider.planner2d film BRAIN ARENA GIF`, with the plates and blows, and with score's `--episodes` (and
`--first`) the episode score ran, as alone an arena draws other noise; in 3D, on six legs in MuJoCo, a teacher in a
flat with `python -m spider.body3d teacher [--follow] <planner2d film's arguments, its GIF an MP4>` (`pc/teacher.sh
legs` runs it on many arenas, a TSV row each), a brain in the dock world with
`python -m spider.forage BRAIN gaits/omni5.npz ARENA OUT.mp4 --speed 20 --size 720 480 --distance 4.9 --elevation -70`,
made a GIF with ffmpeg's `palettegen`/`paletteuse`, which keeps the plates' yellow; a GIF in `films/` shown in the wiki
with a caption), failures included, a good arena and the typical failures: the user reads behaviour from films, not numbers, and ideas come from watching (the wanderer's did).

## Choosing methods

Evolution is not a goal in itself, and no method is ruled out: use whatever works best, and compare where in doubt.
Gradient descent suits what has a right answer to learn from (the servo model, a predictor of the future, distilling
brains into one); evolution suits behaviour judged only by its outcome over a walk; reinforcement learning (e.g. PPO in
massively parallel simulation, the state of the art for legged walking) is a full peer of both, not only a fallback.

Before solving a problem, or a part of one, check whether it has been solved already: a library (as GTSAM for a pose
graph), a known model (as a sonar's inverse sensor model), a tool (as `evo` for trajectory errors) or a paper with the
idea. Take what fits, port what cannot be a dependency (the simulation's hot loop is numba), and write our own only
where nothing fits, saying why in the experiment's Why or the issue. Note what was found in Goals-and-plan ("Methods to
try").

## Tests

`PYTHONPATH=. .venv/bin/python -m pytest tests -q` (about four minutes; `tests/test_brains.py`) pins the behaviour of a
flat reflex and the oracle to the last digit, checks every agent and flag runs, that the compiled reflex matches the
torch one, that the reflex's map follows its path and that `--camera-near` changes what the camera puts in the maps.
Run it before committing a change to `spider/` and on each machine before launching runs there (a stale numba cache
changes the pinned numbers). Pair only runs made on machines that match: pc1 and pc2 match to the last bit, but the
Mac (arm64) differs from them in the last bit of a sine, which a chaotic arena can grow into another episode (the
wiki's exp98 and exp101). Add a test when fixing a bug that one would have caught; when a behaviour change is meant,
pin the new numbers in the same commit. A bug found in passing is fixed at once, or, if the fix is big, becomes an
issue (label `bug`); either way, the wiki notes which results it spoiled.

## Computing

Long runs go through a pueue queue on the Mac, pc1 and pc2 (the wiki's Computing-on-PCs): `pc/submit.sh HOST ...`
queues one, `pc/status.sh` shows the queues, `pc/pull.sh HOST...` brings a PC to the Mac's HEAD (push it first), and
`pc/gate.py` starts a run only when its threads and memory fit. Give every run the threads it really takes; MuJoCo,
numba and torch start a thread per core unless `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` and `--threads` say otherwise
(a full-life MuJoCo check once ran 55 threads a worker and had to be stopped, exp239).

## Documentation and GitHub

The README is the shop window: what the project is, the highlights with their pictures, the gaits to use and how to run
it. Details and every experiment with its numbers go to the wiki (clone
`https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain.wiki.git`, one Markdown file per page, `Home.md` lists
them); a result worth showing also gets a line in the README's highlights. GitHub shows only the first 512,000 bytes of
a wiki page: when Experiments nears that, move its oldest 50 to a page of their own (as `Experiments-51-to-100`; two of
25, as `Experiments-126-to-150`, when 50 would near it too) and repoint the links, the issues' comments' too. Before
pushing the wiki, `python -m spider.wiki_check WIKI --issues` finds a page near that, a link that no longer resolves (as
when a heading gains its verdict) and, among the lines not pushed yet, one longer than 120 characters (but an image's or
a table's row or a line of one word, as a long link) or a wrapped line that GitHub would show as a list item, a quote or
a heading, and a Plan row against the Plan's rules (a number reused or lost, a status out of place, an expN or #N that
is not there). Anything worth coming back to becomes an issue (labels `experiment`, `hardware`, `walking-skeleton`).

## Time on the robot

Prepare it as a session: the steps in `robot/session.py`, checked first against the model with `robot/sim_robot.py`
(`--sim`), copied with `robot/deploy.sh`, summed up with `robot/session_report.py` (wiki, Robot sessions).

## Looking after the robot

The servos (Hiwonder LX-224HV, 11.1 V bus servos; replacements are sold singly, but only the HV model fits) wear out,
and a long experiment can overheat them. During any experiment longer than a few walks:

- Read the temperature and voltage of every servo between runs (the SDK in
  `/usr/local/lib/python3.11/dist-packages/common-1.0-py3.11.egg/common/ros_robot_controller_sdk.py`, e.g.
  `bus_servo_read_temp`), log them with the run, and pause while any servo is hot (well before its over-temperature
  protection trips, about 85 °C), with the servos released (`walk_brain.py` lies down after a walk).
- Watch the supply voltage (`robot/shutdown.py`'s `battery`); on the battery, stop at 11.1 V.
- Prefer smooth brains (`--smooth`): jerky commands wear the gears and draw current spikes.
- Note a servo whose tracking error or temperature keeps growing compared with the others: it is wearing out.

## The stand

Improve the stand when it becomes the bottleneck, not before. So far:

- The overhead camera is an iPhone (Continuity Camera, locked) on a tripod high above the floor the robot walks on,
  its widest lens (Apple's 0.5x): 1920 × 1440 at about 24 fps; from about 1.3 m it sees about 3.5 × 2.7 m of floor.
  Record with `robot/overhead_rec.swift` (CAMERA iPhone). An AprilTag (tag36h11, id 1, 64 mm) on the claw gives the
  body's true heading in each frame (the wiki's Robot sessions). The webcams (a Logitech Brio 305, a Canyon CNS-CWC5)
  are no longer used: the iPhone's picture is better.
- A bench power supply (OWON SPE3103, issue #2, the wiki's Power-supply) is bought but not connected yet: the robot
  still runs on its battery.

## Filming walks

Bring the robot back to the start yourself between filmed walks instead of asking the user: find where it is and which
way it faces in a frame from the overhead camera, walk it back with a learned brain (more tests on the real robot do no
harm: omni2 can go any way and turn), then fine-tune its place with the stock gait (`robot/walk_sdk.py`) or a few short
commands. Ask the user only when it is stuck, has fallen or is out of the frame.
