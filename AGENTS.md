# Instructions for agents

## The aim

The robot is to become a continuous evolutionary experiment: it lives on a bench power supply (no battery wear),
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

- Task: the robot lives on its own in a flat in MuJoCo: finds the mats (not all seen at first), rests on them (a belly
  touch counts), avoids walls, furniture and chair legs, with a limited battery, mats with a limited stock that
  refills, noisy sensors and small mats. Mats do not move, appear or vanish. Energy over the battery's capacity is
  offspring.
- Fixed: physics, gait, sensors and their measured noise. Only the brain changes. Learn anywhere; only MuJoCo judges.
- Measure: one number, net energy over a life (offspring included) minus a contact price fixed in advance, on held-out
  test flats never trained or tuned on, against `still` and `lie`, with seeds and confidence intervals. Episodes of
  2 h to iterate, a week for the verdict. Solved: net energy > 0 in every test flat over a week.
- Each cycle: build the whole system first, then break down the best system's failures by cause and work only on the
  largest; before improving a component, swap in a perfect one (ceiling analysis). Write down how far a run will move
  the measure before running it; no run without that. Ratchet: only what beats the noise goes in. Standard parts get
  a standard method from the literature; search inside a component is an optimizer's job (RL, evolution), not hand
  rules.
- Stuck: 5 experiments in a row without moving the measure: change the approach (the literature or an optimizer
  instead of another patch), redo the failure breakdown and tell the owner.
- From experiment 465 on each entry has **Cause.** (the failure cause it attacks and its share) and **Measure.**
  (the measure before, expected and, when done, after), checked by `spider.wiki_check`.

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

- A Logitech Brio 305 (1080p at 30 fps, 70° diagonal, fixed focus, no infrared) on the Mac: OpenCV index 0 with
  `cv2.CAP_AVFOUNDATION`. With the dimmest floor lamp on it sees the robot well; in the dark it sees nothing, so night
  runs need a lamp. Still to do: mount it high, looking down (from 2.5 m it covers about 3.0 × 1.7 m), clear about
  1.5 × 1.5 m of floor of cables, and print ArUco markers for the robot's back and the corners of the floor.
- The overhead camera (since 2026-12-09) is the Canyon CNS-CWC5, hung at its highest (the lens 1522 mm above the floor), looking down: about 1.04 mm per
  pixel in the middle of the frame (measured on an A4 sheet), so 1920 × 1080 covers about 2.0 × 1.1 m of floor; the
  robot, 0.47 m across, is about 450 px. Daylight from a window. Grab frames by the device's name
  (`-f avfoundation -pixel_format nv12 -framerate 30 -video_size 1920x1080 -i "Canyon CNS-CWC5 Webcam:none"`): the
  indices change, and index 1 once gave another camera. The first 2–3 s are dark while the exposure settles.
- A Canyon CNS-CWC5 (1080p, a 1/4" tripod thread). Uncompressed it gives 1080p at only 5 fps over USB 2.0, and ffmpeg
  picks that format; AVFoundation's `420v` format (decoded on the Mac) gives 1080p at up to 30 fps (19 fps in dim
  light), recorded with an `AVCaptureMovieFileOutput`.
- An iPhone as a Continuity Camera (1920 × 1440 at 60 fps through ffmpeg's avfoundation with
  `-use_wallclock_as_timestamps 1`); only its 1× lens is available on the Mac.
- A bench power supply is to replace the battery for long experiments.

## Filming walks

Bring the robot back to the start yourself between filmed walks instead of asking the user: find where it is and which
way it faces in a frame from the overhead camera, walk it back with a learned brain (more tests on the real robot do no
harm: omni2 can go any way and turn), then fine-tune its place with the stock gait (`robot/walk_sdk.py`) or a few short
commands. Ask the user only when it is stuck, has fallen or is out of the frame.
