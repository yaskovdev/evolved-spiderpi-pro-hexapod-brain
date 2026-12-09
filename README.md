# Evolved SpiderPi Pro hexapod brain

An attempt to evolve the behaviour of a real [Hiwonder SpiderPi Pro](https://github.com/Hiwonder/SpiderPi-Pro) hexapod
in simulation, with the approach of [evolved-robocode-robot](https://github.com/yaskovdev/evolved-robocode-robot):
an evolved neural network, then transfer to the real robot.

![The model walking with the stock gait of the Hiwonder SDK](spider.gif)

## Model

`spider/model.py` builds an approximate [MuJoCo](https://mujoco.org) model: 18 position-controlled servos (LX-224HV,
1.96 N*m), IMU, ultrasonic range finder, foot contacts. Known: the total mass (3.1 kg), the default stand of the
Hiwonder SDK, the hip mounts, the leg segment lengths (44.5, 75.2, 137.7 mm) and the body size, checked against the CAD
assembly (STEP) from Hiwonder, and the servo lag and stiffness, fitted to the real robot (see below). Guessed: the part masses.
The arm is only a mass on the body so far.

The CAD check made the tibia 11 mm longer (126.5 mm came from the inverse kinematics of the SDK) and raised the hips
25 mm, to the middle of the body. The gaits below were evolved on the old model; on the refined one they lose little
(test on flat ground, and on 6 cm bumps for the gaits evolved on rough ground):

| Gait | Old model | Refined |
|---|---|---|
| mod1 | 1.62 | 1.60 |
| cpg1 | 1.49 | 1.47 |
| rough-cpg1 | 1.29, bumps 1.14 | 1.25, bumps 1.14 |
| rough-cpg1-ft | 1.22, bumps 0.72 | 1.18, bumps 0.81 |
| rough-mod1 | 1.53, bumps 1.30 | 1.47, bumps 1.30 |

## The real robot

### Connecting to it

Out of the box the robot is its own WiFi access point, so a computer on it loses the internet. The WonderPi app (iOS)
moved it to the home WiFi: in its LAN mode, with the phone on the home 2.4 GHz network, the app writes the network into
`/etc/wifi/wifi_conf.py` on the robot. Then, with the IP address the robot got there, `ssh pi@<ip>` (the default
password of the image; `ssh-copy-id` for a key). Nothing else needed changing: after a reboot the robot joins the home network
by itself, at the same address (if it cannot, it falls back to its own access point).

### Matching the model to it

`robot/capture_sdk_gait.py` runs on the robot (Raspberry Pi 5, over ssh, with the Hiwonder service stopped) and
records into `robot/captures/sdk_gait_capture.json` the stand of the SDK, every servo command of its walking
(`ik.go_forward(ik.initial_pos, 2, 50, 80, 2)`, what the joystick and the remote control of the app use), and servos
1-3 (one leg) read back while it walks. The inverse kinematics of the SDK is compiled, but it takes the legs 44.6, 75.0
and 136.5 mm long, as the CAD check found. Run on the robot with a fake servo board (`robot/calibrate_sdk_ik.py`), it gives the servo positions for
27 positions of each foot: a linear fit turns positions into the joint angles of the model within 3 positions (0.7°).

The walking of the SDK is a tripod with inverse kinematics: 10 commands per cycle, 80 ms each, 50 mm steps; each leg
is in the air for 3 of the 10, so all six feet stand for a fifth of the cycle. The servos do not keep up: they lag
behind the commands like a first-order system with a time constant of 0.12-0.17 s and cover only 55-65% of the
commanded swing at this 1.25 Hz rhythm. The model followed its commands almost exactly, so it now has a first-order lag,
`SERVO_TAU` = 0.14 s (randomised ±30% per episode). Under load the femurs of the real robot also sag twice as far as
in the model (14 positions in the stand against 7), so the servos are softer too.

A check on the floor (`robot/walk_sdk.py`): 10 cycles of the SDK walking (8.24 s) took the real robot 31.5 cm forward,
fairly straight, against 50 cm by design. The model walked 55.9 cm with its old servos, 39.2 cm with the lag, and
32.9 cm with the servo stiffness `SERVO_KP` halved as well (20 → 10 N*m/rad), as the sag suggests (31.7 ± 5.1 cm over
20 randomised episodes). With both, the simulated leg follows the recorded one within 2-7 positions (0.5-1.7°) instead
of 12-16.

All gaits below were evolved with the old, fast and stiff servos. With the fitted ones they lose a lot (test on flat
ground and on bumps up to 2, 4, 6 cm):

| Gait | Old servos | Fitted servos |
|---|---|---|
| sdk (stock, `spider/stock.py`) | 0.50, 0.48, 0.25, -0.02 | 0.20, 0.24, 0.04, -0.16 |
| ik-tripod (`spider/baseline.py`) | 1.26, 1.21, 0.97, 0.50 | 0.90, 0.92, 0.65, 0.27 |
| gait4 | 1.50 (flat) | 0.94, 0.98, 0.80, 0.26 |
| mod1 | 1.60, 1.54, 1.18, 0.42 | 0.56, 0.63, 0.27, -0.07 |
| cpg1 | 1.47, 1.24, 0.44, -0.24 | -0.23, -0.18, -0.30, -0.40 |
| rough-cpg1 | 1.25, 1.27, 1.23, 1.14 | 0.15, 0.18, 0.13, -0.01 |
| rough-cpg1-ft | 1.18, 1.11, 0.96, 0.81 | 0.57, 0.51, 0.39, 0.19 |
| rough-mod1 | 1.47, 1.46, 1.41, 1.30 | 0.28, 0.39, 0.27, 0.05 |

The evolved gaits step at 1.5 Hz and counted on servos reaching their targets: with the lag their steps get shorter,
their feet slide and hit the bumps. They need evolving again on the fitted servos. The gaits made by hand from the
geometry (ik-tripod, and gait4, evolved from it) hold up best. The stock gait of the SDK walks 4.1 cm/s in the model,
its stance feet sliding 6.4 cm/s, on more than four feet on average. The two forward gaits of the app buttons (action
groups `go_forward_low` and `go_forward_middle`, 4 keyframes without inverse kinematics) score -0.03 and 0.18: the
middle one walks 12 cm/s but slides 26 cm/s.

The first evolved gait on the real robot: `robot/walk_brain.py` runs gait4 on the Raspberry Pi itself, 25 times a
second as in the simulation (with the `spider` package copied next to it). Reading all 18 servos takes the whole 40 ms
period, so each period reads half of them in turn. gait4 turns out not to use its senses at all (the model walks the
same with them fixed), so this costs it nothing. It walked 63.5 cm in 4 s and 127 cm in 8 s, about straight: 16 cm/s,
four times the stock gait at its default settings (stride 50 mm) and faster than the model's 12.8 cm/s (logs in
`robot/captures/walk_gait4*.json`). Before switching the robot off, `python3 robot/shutdown.py` on it prints the battery
voltage and powers the Raspberry Pi off.

The IMU's axes, found by tilting and turning the robot by hand: x right, y forward, z up, the gyro in degrees a second.
Its roll rate comes only in steps of 15.6 degrees a second (apparently the board loses the low byte), and its pitch rate
drifts by a few degrees a second, so `walk_brain.py` measures the bias while the robot stands. The gaits from scratch on
the real robot, 4 s each (the model's distance with nominal physics in brackets): mod1 58 cm with the IMU fed as level
and 54 cm with the real one (48.6), rough-mod1 42 cm with the real IMU (38.5), all about straight (`robot/captures/walk_*.json`). On flat ground they
hardly need the IMU, in the model as well. The real robot again walks 10–30% farther than the model.

mod2 (`gaits/mod2.npz`) is mod1's brain evolved again from zero weights on the fitted servos, on the GPU (population
48 × 4 episodes, 400 generations): test 1.52, where mod1 gets 0.56 with these servos. In the model it walks 88 cm in
4 s with nominal physics (85 ± 8 cm randomised), the real robot 87 cm, about straight with a slight turn to the left
(`robot/captures/walk_mod2_imu.json`): a gait evolved on the fitted servos walks on the real robot as in the model.

mod3 (`gaits/mod3.npz`) is the same from zero weights with a population of 384 × 8 episodes, 800 generations: test
1.75, as jerky as mod2 (1.87 against 1.89 on `--smooth`'s measure, below). Its step size grew to over 20 times the
weights without the test falling, so its units probably work as switches, which do not care how large the weights are.
Not tried on the real robot yet.

mod4 (`gaits/mod4.npz`) is mod3 trained on with `--smooth 0.3` (sigma 0.05: 0.3 broke it, its weights are large; 1000
generations): nearly as fast (1.72 without the penalty against 1.75) with a third of the jerk (0.66 against 1.87).

On the real robot mod4, turn2 and omni1 (below) twitched and floundered instead of walking. Its logs show why: the
commands changed about ten times as sharply as in the model (the RMS of their second difference 93–109 servo pulses
against 10.5), and replaying the logged senses through the brain offline, the jerk goes with gravity. The model fed the
body's exact orientation, the robot the accelerometer, which also feels every foot landing: from one period to the next
its gravity changed by 0.2–0.35, the model's by 0.003. The brains evolved for many episodes have strong weights, and the
noise drives them into a loop with the body's shaking. With gravity fed as level (`level`) the same brains walked
smoothly on the real robot: RMS 15–19 (`robot/captures/walk_*_level.json`). Walking that way the real accelerometer
still shakes more than the model's (its steps 0.14–0.2 g against 0.06–0.09), standing it is quiet (0.002 g;
`imu_standing.json`).

So now the model senses as the robot does: gravity comes from the model's accelerometer with an added vibration
(0.05–0.2 g, drawn per episode) and a small offset, smoothed the same way in the model and on the robot
(`GRAVITY_SMOOTHING` in `spider/brains.py`: each sample moves the estimate 0.3 of the way); each period only half the
servos are read, in turn, as `walk_brain.py` does; the roll rate comes in the gyro's steps. Without the smoothing the
model now reproduces the real jerk (mod4 76–86, mod2 42–170); with it, 25–31. The gaits' scores with these senses are
a little lower (mod4 1.43 against 1.50 on the first test seed with nominal physics), as they were evolved with the
clean ones.

Trained on with these senses (`--smooth 0.3`, sigma 0.05, 1500 generations, population 96 × 8 episodes), the three
brains got both faster and smoother. On the 16 test seeds, without the jerk penalty, with the penalty itself, and the
RMS of the second difference of the commands in servo pulses:

| gait | from (its fitness, jerk, commands' jerk) | fitness | jerk | commands' jerk |
|---|---|---|---|---|
| mod5 (`gaits/mod5.npz`) | mod4: 1.30, 2.27, 28 | 1.71 | 0.63 | 11 |
| turn3 (`gaits/turn3.npz`) | turn2: 1.17, 1.92, 24 | 1.38 | 0.85 | 16 |
| omni2 (`gaits/omni2.npz`) | omni1: 0.45, 1.05, 20 | 0.67 | 0.46 | 12 |
| omni3 (`gaits/omni3.npz`), 1000 generations more | omni2: 0.67, 0.46, 12 | 0.72 | 0.47 | 12 |
| training (`runs/sense-mod-zero`) | nothing: modular walk from zero, 3000 generations | | | |
| training (`runs/rough-sense-omni1`) | a champion between omni2 and omni3, on 3 cm bumps, 1500 generations | | | |

Their commands' jerk is now at or below what the real robot showed walking smoothly with `level` (15–19).

On the real robot they walk as smoothly as in the model, now without `level` too (`robot/captures/walk_mod5*.json`,
`walk_turn3_*.json`, `walk_omni2_square.json`; the commands' jerk, the model's in brackets): mod5 10.9 (11), 10.8 with
`level`, where mod4 without it showed 93–109, going almost straight (-7° in 6 s, 6° in 4 s); turn3 17.5 and 19.5 (16),
turning 24 °/s left and 31 °/s right where 28.6 °/s is asked; omni2 14.9 (12) going forward, back, left and right for
2 s each, its heading off by 2° at the end.

![mod4 before the robot's senses, twitching, and mod5 after them, on the real robot](gaits/mod4-mod5-real.gif)

## Goals

The robot is to become a continuous evolutionary experiment: living on a power supply, watched by an agent that runs
brains on it, refits the model to what it did and evolves on, in simulation or on the robot itself (see `AGENTS.md`).

To live on its own, the robot needs motivation. Candidates from the research on intrinsic motivation:

- **Homeostasis:** "hunger" grows with time, "food" is coloured blocks it finds with the camera and picks up with the
  arm. "Fatigue" is the temperature of the servos: a natural need to rest that also looks after the hardware. On the
  power supply there is no charge to keep up, so a virtual battery stands in for it: it drains even at rest (so that
  standing still is not the best strategy), faster when walking, and fills when the robot "eats": stands close to an
  AprilTag ("food") for a few seconds, as its own camera sees. The brain sees only the charge, not the rule, which must
  be strict, or evolution will cheat it. The model gets the same battery and food.
- **Curiosity:** a reward for what it cannot predict yet (Schmidhuber; Oudeyer).
- **Empowerment:** a drive towards states where it can influence more, such as not falling over or getting stuck
  (Klyubin, Polani, Nehaniv; Salge).

Curiosity and empowerment serve survival too, but their worth cannot be computed, so they are drives of their own
whose weights evolution tunes, as in "Where do rewards come from?" (Singh, Lewis, Barto): the fitness is how long the
robot lives, the drives only help it. They conflict (to explore or to eat while the battery is low), so their weights
depend on the robot's state, a small evolved module like neuromodulation.

The drives give no commands themselves; they are terms of one cost, and the higher brain plans with the world model
(step 6 of the plan) every 1–2 s:

1. Sample a few dozen commands (turn, forward, sideways).
2. Imagine where each leads: the next state from the world model.
3. Score each: hunger (how much nearer the food), fatigue (how much it heats the servos), curiosity (how much the
   ensemble's predictions disagree), empowerment (how different the states reachable from there are), weighted by
   the state.
4. Send the best to the walking brain, as the commands now given by hand.

Later a network can learn to give a good command at once, without the search: a habit learned from planning.

### Plan

Optimistic: possible in principle, but with no guarantees on this hardware.

Next, once the runs under way end (omni on flat ground, omni on bumps, modular walk from zero on bumps): a walking
skeleton, every layer below in its simplest form, working together on the robot end to end, to find where the real
bottlenecks are. Then improve one layer at a time.

- Sense: the ultrasonic range finder (simpler than the camera).
- Drive: one, wandering without bumping into things (the distance covered, minus collisions).
- Higher brain: a tiny network from the range to the turn, forward and sideways commands, evolved in a flat world on the
  GPU where the robot is a disc moving as omni2 does the commands (with its measured errors as noise).
- Walking brain: omni2 as it is.
- On the robot: both brains on the Pi in one loop.
- The overhead camera only records the path, to compare it with the flat world.

1. **Smooth walking and turning, then any direction on command.**
   - Smoothness as in CAPS ([arXiv:2012.06644](https://arxiv.org/abs/2012.06644)): besides the jerk penalty, penalise
     jumps of the outputs under small sensor noise, and add the same low-pass filter on the outputs in the model and on
     the robot.
   - Style commands next to speed and turn (step frequency, step height), as in Walk These Ways
     ([arXiv:2212.03238](https://arxiv.org/abs/2212.03238)).
2. **Robustness and getting up after a fall.**
3. **Automatic sim-to-real:** an overhead camera with ArUco markers, refitting the model to what the robot did, perhaps
   learning on the robot itself.
   - A small network as the servo model ([arXiv:1901.08652](https://arxiv.org/abs/1901.08652)), refitted every night
     to the camera data.
   - On the robot, tune only a few parameters, for example by choosing from a repertoire of gaits as in "Robots that can
     adapt like animals" ([arXiv:1407.3501](https://arxiv.org/abs/1407.3501)) and learning without resets
     ([arXiv:2204.03655](https://arxiv.org/abs/2204.03655)); full learning on the robot is too hard on its servos.
4. **Senses:** wandering with the ultrasonic sensor, chasing a ball with the camera.
5. **A hierarchy of brains:** a higher brain gives commands to the walking brain (football with a ball, following a
   person, tag).
   - A repertoire of gaits from MAP-Elites ([QDax](https://github.com/adaptive-intelligent-robotics/QDax)) as the lower
     level, as in hierarchical quality-diversity ([arXiv:2204.05726](https://arxiv.org/abs/2204.05726)).
   - Signs that the higher brain lacks a command: it keeps a command at its limit, switches quickly between commands to
     make up a missing one, does better on an ideal body that does any command exactly than on the walking brain, or,
     given a spare output that costs it something, uses it. Then teach the walking brain the missing command.
   - Who chooses the commands: the basic ones (speed, turn, sideways) are ours, as they are clear and easy to check on
     the robot; further skills can be found without us, with descriptors learned by an autoencoder as in AURORA
     ([arXiv:1905.11874](https://arxiv.org/abs/1905.11874)) or skills that only have to differ, as in DIAYN
     ([arXiv:1802.06070](https://arxiv.org/abs/1802.06070)) and DADS
     ([arXiv:1907.01657](https://arxiv.org/abs/1907.01657)); we look at what they do and name them.
   - The higher brain does not need the legs, so it evolves in a flat world on the GPU, millions of steps a second: the
     robot a disc that moves as the walking brain does the commands (as measured, with its errors as noise), with the
     virtual battery, the servos' heat, food tags and the camera's field of view. Only the walking brain needs MuJoCo.
6. **Optional: imagining the future.** A predictor learned from the robot's own data ("after command X I will be
   there") built into the higher brain, which tries commands in it before acting; evolution shapes how the brain uses
   it, as World Models evolved a controller on top of a learned predictor
   ([arXiv:1803.10122](https://arxiv.org/abs/1803.10122)). Its errors drive curiosity: disagreement of several
   predictors shows where they are unsure before acting ([arXiv:1906.04161](https://arxiv.org/abs/1906.04161)).
   A first step, after PETS ([arXiv:1805.12114](https://arxiv.org/abs/1805.12114)):
   1. The robot walks for an hour or two on random commands of 1–2 s each, logging the command, the IMU and its shift
      seen by the camera.
   2. An ensemble of about five small networks learns to predict the IMU and the shift after a command.
   3. The higher brain samples a few commands in the ensemble and picks the best, on the Pi itself.
   4. Evolution tunes how it picks: the weights of the goals and of curiosity, how far ahead it looks.

Throughout: if the CPU side of evolution becomes the bottleneck, move CMA-ES to the GPU next to MJX with
[evosax](https://github.com/RobertTLange/evosax).

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spider.check
```

`spider.check` writes `spiderpi_pro.xml`, checks that the robot stands and that the stock gait of the SDK moves it,
and renders `stand.png` and `walk.png`. `.venv/bin/python -m spider.baseline sdk spider.gif` records `spider.gif`.

## Evolving a gait

`spider/walker.py` is the task. The brain (a network with one hidden layer) sees only what the real robot can sense:
servo angles, the IMU (gravity in the body frame, gyro) and a clock (sin and cos of a 1.5 Hz phase). At 25 Hz it sets
the servo targets as offsets from the stand. Commands arrive with a delay, and the servos follow them with the
lag fitted to the real robot, no faster than they can turn. Every episode randomises masses, friction, servo strength and speed, damping, delay and sensor noise.
Fitness: metres forward in 10 s (up to 0.2 m/s), minus sideways drift, energy and a fall, and what a real robot could
not get away with: 0.3 per metre the stance feet slide, 1 per second anything but the feet touches the ground, 0.2 per
second fewer than three feet stand on it.

The first run, rewarded for speed alone, reached 0.5 m/s by hopping on about two feet with the stance feet skidding:
the physics allows it, a real servo robot would not. Hence the speed cap and the penalties. Their weights are calibrated
on a hand-made tripod gait with inverse kinematics (8 cm steps): it scores about +1, the hopper about -3, standing 0.

From zero weights, even with the penalties growing slowly, the search settled on standing still: a random network only
shuffles and slides. So `--start tripod` starts it from a network taught (by gradient descent, `spider/tripod.py`) to
imitate the tripod gait from the clock; evolution then improves it and can change anything, using all the inputs.

```
.venv/bin/python -m spider.evolve --run runs/gait4 --start tripod --sigma 0.05 --ramp 0 --generations 3000 --population 64 --episodes 4
.venv/bin/python -m spider.show runs/gait4/champion.npz
```

The result, `gaits/gait4.npz` (run 4, generation 1700): a tripod gait at the 0.2 m/s cap, on 3.1 feet on average, the
stance feet sliding about 1.5 cm/s, nothing but the feet touching the ground, the body level within 1 degree. It scores
1.50 on the test episodes, the imitated hand-made gait 0.9.

![Evolved gait](gaits/gait4.gif)

### Gaits from scratch

Can evolution find a gait without being shown one? Experiments, results in `gaits/`:

| Run | Idea | Test | Result |
|-----|------|------|--------|
| mod1 | `--brain modular`: one small network (8 hidden) shared by all six legs, each seeing its own angles, its neighbours and the clock shifted by an evolved per-leg phase; right legs mirrored. 177 parameters | 1.62 | From zero weights. A tripod gait at the cap: the phases evolved into exactly the two classic tripods ({lf, lb, rm} and {lm, rb, rf}), 3.2 feet down, slip 1.3–1.7 cm/s, body level. Positive from generation ~90, plateau by 600 |
| assist1 | `--brain flat --assist-fade 600`: the usual 26→16→18 network from zero weights, with a hand holding the body up and level that weakens to nothing by generation 600 | −0.05 | Failed. While the hand was strong the search leaned on it (−9.3 on the tests without it); around generation 380 it switched to standing still and stayed there |
| cpg1 | `--brain cpg`: the modular brain without the shared clock. Each leg has its own oscillator with an evolved frequency, Kuramoto-coupled to its neighbours and the leg opposite with evolved phase differences, and a fourth module output that speeds up or slows down its own oscillator. 185 parameters | 1.49 | From zero weights. Not a tripod but a metachronal wave, as insects walk: on each side the phase runs from front to back 0.69π apart, the sides in antiphase. The oscillators' own frequency evolved to 0.9 Hz; the feedback from the legs drives them at 1.56 Hz. 3.2 feet down, slip 2.4–2.6 cm/s, body level. Positive from generation ~150, still creeping up at 840 |
| me1 | `spider.map_elites --brain flat`: MAP-Elites (Cully et al. 2015) with the flat network. The archive keeps the best brain for each share of time each foot is down (5 levels per leg); penalties at full strength from the start | −0.05 | Failed. In 685 iterations (165k brains) the archive filled 12 000 of 15 625 cells with different ways of shuffling, but none walked: the best stand still, the very best on one tripod with the other three legs lifted. Variety of contact patterns alone is not a stepping stone to walking |
| reflex1 | `--brain reflex`: the modular brain with no rhythm given at all, no clock and no oscillators; instead each leg's module keeps two values of memory (its own outputs fed back). 189 parameters | 0.05 | Failed, though not quite standing: a slow rhythm (0.25 Hz) emerged, but the robot crept at 2 cm/s with the body pitched 30°, stuck there from generation 400 to 1100 |
| rough-cpg1 | `--brain cpg --terrain 0.05`: cpg1's brain, from zero weights on rough ground (bumps up to 1.25–5 cm) | 1.21 | Walks on bumps up to 6 cm (see Rough ground). The feedback came alive: its output swings between −1 and +1 (cpg1's sat at +0.98), and without it the test drops from 1.19 to 0.76. Positive from generation ~150, plateau about 1.21 by 1300 |
| rough-cpg1-ft | `--start gaits/cpg1.npz --brain cpg --terrain 0.05 --sigma 0.05 --ramp 0`: cpg1 fine-tuned on the same rough ground, for comparison | 0.89 | Better on bumps than cpg1 (see Rough ground), but worse than rough-cpg1 from zero, and the feedback stays dead (its output at +0.99): it got by with a slower rhythm (1.37 Hz) instead of listening to the legs. Plateau from generation ~300 |
| rough-mod1 | `--brain modular --terrain 0.05`: mod1's brain, from zero weights on rough ground | 1.41 | The best on bumps (see Rough ground): again the two classic tripods, {lf, lb, rm} and {lm, rb, rf}, 0.95π apart, but now leaning on the senses: with the sensors fixed at their mean values the test drops from 1.42 to 0.80 on 5 cm bumps (mod1: 0.97 to 0.88). Plateau about 1.41 from generation ~1150 |

What made walking evolvable was the build of the brain, not help in the search: with one module for all legs and
a rhythm per leg (a phase of the clock, or an oscillator), a gait appears from zero weights; the flat network finds
none, with a hand holding it up or with an archive of thousands of ways to shuffle.

```
.venv/bin/python -m spider.evolve --run runs/mod1 --brain modular --hidden 8 --generations 2000 --population 48 --episodes 4
```

![Modular gait from scratch](gaits/mod1.gif)

```
.venv/bin/python -m spider.evolve --run runs/cpg1 --brain cpg --hidden 8 --generations 2000 --population 48 --episodes 4
```

![CPG gait from scratch](gaits/cpg1.gif)

### Rough ground

On flat ground the brains hardly need their senses: cpg1's feedback output stays at its maximum, and mod1 still walks
(0.84 against 1.57) with all its sensors blanked. `--terrain H` makes the ground rough: random smooth bumps about 10 cm
across, up to a random height between H/4 and H, new in every episode (training and tests). The gaits evolved on flat
ground break on it (tests at bumps up to 0, 2, 4, 6 cm): mod1 1.62, 1.54, 0.95, 0.30; cpg1 1.49, 1.21, 0.29, -0.39.
`python -m spider.show <npz> <gif> <terrain>` shows a brain on rough ground.

Evolved on rough ground from zero weights, the CPG brain gets a gait that hardly cares about the bumps (rough-cpg1:
1.29, 1.32, 1.25, 1.14) and finally uses its feedback: the output that speeds up or slows down each leg's oscillator
swings over its whole range within a step (cpg1's was stuck at the maximum), and fixing it at zero costs a third of
the test (1.19 → 0.76 on 5 cm bumps). The rhythm is slower than cpg1's, 0.86 Hz. Fine-tuning cpg1 on the same ground
instead (rough-cpg1-ft: 1.22, 1.22, 1.16, 1.00, 0.72) does not get there: the search stays near a gait that ignores
its feedback, which remains at the maximum, and only slows the rhythm down. Feedback evolved only when it was there
from the start.

The modular brain with a shared clock does even better from zero on rough ground (rough-mod1: 1.53, 1.54, 1.50, 1.45,
1.30) and also learns to use its senses. With the sensors fixed at their mean values (the clock still running), mod1
loses little (1.65 → 1.55 on flat ground, 0.97 → 0.88 on 5 cm bumps): its gait is mostly the clock. rough-mod1 loses
a third (1.52 → 1.05 flat, 1.42 → 0.80 on bumps): on rough ground the legs react to what they feel.

```
.venv/bin/python -m spider.evolve --run runs/rough-mod1 --brain modular --hidden 8 --terrain 0.05 --generations 2000 --population 48 --episodes 4
```

![Modular gait evolved on rough ground](gaits/rough-mod1.gif)

```
.venv/bin/python -m spider.evolve --run runs/rough-cpg1 --brain cpg --hidden 8 --terrain 0.05 --generations 2000 --population 48 --episodes 4
```

![CPG gait evolved on rough ground](gaits/rough-cpg1.gif)

For comparison, gaits that follow a clock and ignore the senses, on the same episodes (`python -m spider.baseline`;
`python -m spider.baseline KIND GIF [TERRAIN]` records one): the stock gaits of the robot (see The real robot) and a
tripod with inverse kinematics (the stance feet move in straight lines, a 7 cm stride, lifted 3 cm). With the fast
servos the tripod got 1.26 on flat ground, close to the evolved gaits, and lost 60% on 6 cm bumps (rough-mod1 12%,
rough-cpg1 9%, mod1 evolved on flat ground 74%), stubbing its feet against them. The stock gait of the SDK on 5 cm
bumps, with the fitted servos:

![Stock gait of the SDK on rough ground](gaits/sdk-rough.gif)

`spider.evolve` uses separable CMA-ES (pycma), tests the mean every 10 generations on fixed episodes, keeps the best as
`champion.npz` and continues a run from its directory. `spider.show` records a GIF of a brain with nominal physics.

### On a GPU

`spider.evolve --gpu` walks all episodes of a generation at once on an NVIDIA GPU with MuJoCo MJX on Warp
(`spider/mjx_walker.py`; Linux or WSL, a driver with CUDA 13, `pip install -r requirements-gpu.txt`). The episodes are
the same as on the CPU, to the random numbers. On an RTX 3080 Ti against the CPU of a MacBook: 5.4 million steps a
second (40 times as many), a generation of 2048 brains × 8 episodes on flat ground in 29 s (20 times as fast), of
1024 × 8 on 5 cm bumps in 86 s (7.5 times as fast; 2048 × 8 does not fit in 12 GB).

Warp collides with height fields a little differently: on 4 cm bumps the GPU scores gaits 0.02–0.05 lower than the CPU
(on flat ground they agree to 0.003), so a champion from rough ground is checked again with `spider.walker`.

```
.venv/bin/python -m spider.evolve --gpu --run runs/mod-gpu --brain modular --hidden 8 --population 2048 --episodes 8
```

## Turning on command

The first behaviour beyond walking: the brain gets a command, turn left (1), go straight (0) or turn right (-1), and
`--task turn` scores it on doing what it is told, 0.5 rad/s, in three parts of an episode with the commands in a random
order (`walker.turning_fitness`). `--brain steer` is the modular brain with the command as one more input of every leg
(mirrored for the right legs); `--start` with a modular brain begins from its gait, the command's weights at zero.

turn1 (`gaits/turn1.npz`) is mod2 trained on from there on the GPU (population 96 × 8 episodes, 500 generations, test
1.33): in the model it turns 96° and -98° where the command asks for 95°, goes straight within 1° and slides sideways
1 cm. From zero weights the same brain reached 1.24 in as many generations. On the real robot
(`robot/walk_brain.py gaits/turn1.npz 4 turn=L`, `turn=R`) it turned about 90° left and 95° right in 4 s (115° asked),
but jerkily: its targets change 1.6 times as much from one period to the next as mod2's walking straight
(`robot/captures/walk_turn1_*.json`).

The model's servos follow anything, so jerks cost a brain nothing there. `--smooth` weighs a penalty for them: the
squared second differences of the brain's targets, summed over the joints and the steps, per second. Over 10 s mod2
scores 1.89 on it and turn1 2.97.

turn2 (`gaits/turn2.npz`) is turn1 trained on with `--smooth 0.3` (sigma 0.08, 1000 generations): its jerk fell to
0.98, a third of turn1's, while it turns as well (96° and -96° where 95° is asked; 1.37 without the penalty against
turn1's 1.33). With `--smooth 0.1` the jerk fell to 1.50 at 1.42. A steer brain trained from mod3 the same way did worse
(test 0.81 with the penalty against turn2's 1.08). On the real robot it twitched (see Matching the model to it);
turn3 (`gaits/turn3.npz`) is turn2 trained on with the robot's senses.

```
.venv/bin/python -m spider.evolve --gpu --run runs/turn --brain steer --task turn --hidden 8 --start gaits/mod2.npz --sigma 0.1 --ramp 0 --population 96 --episodes 8
```

## Going any way on command

`--task omni` asks for any move: in each segment a turn rate, a speed forward (or back) and a speed sideways, each from
-1 to 1 (1 is 0.5 rad/s left, 0.2 m/s forward, 0.1 m/s left), the speed of the move at most 1. The fitness is how far
the body went the way asked: the distance asked minus how far from where it was asked to it ended up (standing still
scores 0), minus how far the turn missed (`walker.omni_fitness`). `--brain omni` is the modular brain hearing all three
commands, mirrored for the right legs (the turn and sideways change sign); `--start` with a steer or modular brain
begins from its gait, the new commands' weights at zero. On the robot: `robot/walk_brain.py gaits/X.npz 6 turn=0
ahead=1,-1,0 aside=0,0,1`.

```
.venv/bin/python -m spider.evolve --gpu --run runs/omni --brain omni --task omni --hidden 8 --start gaits/turn2.npz --sigma 0.05 --ramp 0 --population 96 --episodes 8 --smooth 0.3
```

omni1 (`gaits/omni1.npz`) is the run above, 1500 generations: test 0.50 (from about -1.5 at the start), 0.63 without
the penalty, jerk 0.45, half of turn2's. In the model, asked each command for 10 s (asked in brackets):

| command | forward, cm/s | sideways, cm/s | turn, °/s |
|---|---|---|---|
| forward | 18.9 (20) | 0.0 (0) | 0.0 (0) |
| back | -15.5 (-20) | 0.2 (0) | 0.0 (0) |
| left | -0.6 (0) | 7.7 (10) | -0.3 (0) |
| right | -0.5 (0) | -7.7 (-10) | 0.4 (0) |
| forward-left | 13.3 (14) | 7.1 (7) | 0.0 (0) |
| turn left | 0.9 (0) | -1.2 (0) | 28.0 (28.6) |
| turn right | 1.0 (0) | 1.1 (0) | -27.7 (-28.6) |
| forward, turning left | 17.3 (20) | 0.0 (0) | 26.2 (28.6) |
| stand | 0.0 (0) | 0.0 (0) | 0.1 (0) |

With `--smooth 0.1` and sigma 0.1 it followed the commands a little more closely (back -16.1, sideways 8.6) with more
jerk (0.56). On the real robot omni1 twitched (see Matching the model to it). omni2 (`gaits/omni2.npz`) is omni1
trained on with the robot's senses: it follows the commands as well or a little better (back -16.6, sideways 8.3, turns
28.8 and -28.6, turning at most 0.4 °/s while asked to go straight) with half the jerk.
Trained on for another 1000 generations (2500 in all), it became omni3 (`gaits/omni3.npz`): sideways 8.8, back -16.8,
turns ±29.0; on the test seeds 0.72 on flat ground against omni2's 0.67, and 0.68, 0.59 and 0.23 against 0.62, 0.52 and
0.11 on 2, 3 and 5 cm bumps it never met, with the same commands' jerk (12).

Of the IMU, only the gyro's yaw rate matters, and only to the brains asked to turn: with it held at zero omni2 scores
0.38 instead of 0.67 (0.30 instead of 0.52 on 3 cm bumps) and turn3 1.18 instead of 1.38, so they steer by how fast they
turn; with gravity or the other gyro axes held at standing, or for mod5 with the whole IMU held, the scores on flat
ground stay within 0.03 (`walk_brain.py` subtracts the gyro's bias). On bumps, which it never met, turn3 does better
without gravity (0.31 against 0.19).

## Acknowledgements

Thanks to [Hiwonder](https://www.hiwonder.com) for the CAD assembly of the SpiderPi Pro, used to check the model.
