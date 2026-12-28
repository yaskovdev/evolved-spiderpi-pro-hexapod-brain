# Evolved SpiderPi Pro hexapod brain

Evolving every part of the behaviour of a real [Hiwonder SpiderPi Pro](https://github.com/Hiwonder/SpiderPi-Pro)
hexapod in simulation and carrying it over to the robot, with the approach of
[evolved-robocode-robot](https://github.com/yaskovdev/evolved-robocode-robot): small neural networks, no hand-written
gaits, a [MuJoCo](https://mujoco.org) model matched to the real robot.

![The model walking with the stock gait of the Hiwonder SDK](spider.gif)

## Highlights

- **Walking from zero weights.** One small network shared by all six legs (177 parameters) found the classic tripod
  gait by itself; with an oscillator per leg instead of a shared clock it found the metachronal wave insects walk with.
  The build of the brain mattered, not help in the search: a flat network found nothing, even with a hand holding it up.

  ![Modular gait from scratch](gaits/mod1.gif)

- **Rough ground.** Evolved on random bumps, the same brain learnt to use its senses: on 6 cm bumps it loses 12% of its
  speed, a hand-made tripod 60%.

  ![Modular gait evolved on rough ground](gaits/rough-mod1.gif)

- **On the real robot as in the model.** With the servos' lag and softness fitted to the robot, a gait evolved in the
  model walked 87 cm in 4 s on the floor, where the model predicted 88; the stock gait of the SDK makes 4 cm/s.
- **Senses as the robot has them.** Brains that walked smoothly in the model twitched on the robot: its accelerometer
  feels every foot landing. Modelled that way, they were evolved again and walk as smoothly on the robot as in the
  model (left: before, right: after).

  ![mod4 before the robot's senses, twitching, and mod5 after them, on the real robot](gaits/mod4-mod5-real.gif)

- **Any way on command.** omni3 goes forward and back, sideways and turns as told (19.5, -16.8, ±8.8 cm/s, ±29 °/s
  for 20, -20, ±10 cm/s, ±28.6 °/s asked). omni5 on the real robot, told to turn, go forward, back and sideways (left:
  the overhead camera, right: the robot's own camera on its claw):

  ![omni5 on the real robot: turning, forward, back and sideways on command; right, what the claw's camera sees](gaits/omni5-real.gif)
- **A higher brain in a flat world.** A 39-parameter network from the ultrasonic range to the commands, evolved in five
  minutes on a laptop with the robot as a disc, wanders through cluttered arenas without touching anything. Put in
  charge of omni3 in MuJoCo, it does the same on six legs: as far, as much of the floor, next to no touching.

  ![The higher brain steering omni3 through an arena in MuJoCo, four times as fast as real time](gaits/wander1.gif)
- **Hunger.** With a virtual battery that drains even at rest and AprilTag "food" on the walls, a higher brain learnt
  to find a tag with the camera, walk up to it and eat: in half of the test arenas it lives the whole four minutes.
  It also learnt to wait by a tag until the food grows back ([Foraging](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Foraging)).
- **Memory beats imagination.** A planner that imagines 128 futures with a learned model of its body lived longer than
  any reflex, but the same small reflex network given the planner's memory beat it
  ([Planner](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Planner)).
- **Six hours in a flat, on six legs.** That memory grew into a hand-made teacher: a map of the walls from the sonar
  and the camera, the chargers it has found and when an emptied one may come back. A small recurrent network, the
  pupil, is distilled from it: it reads the same memory and gives the commands itself. Its world has no tags: the
  chargers are plain mats on the floor, and it knows where it is from its steps and the gyro, mended by the walls'
  directions. Its decisions at a wall weigh 16 times as much in the fit, as it otherwise learnt too little of them and
  wedged against walls. Over eight flats and 1024 six-hour lives it dies 36 times, the teacher 30 (exp234). Here it
  (`gaits/pupil-mats1.npz`) drives omni5 in MuJoCo through the home flat for six hours: 70 dockings, asleep and
  charging 92 % of the time. 1920 times real time, the first 600 s at 40 (orange rings: dockings, grey: an emptied
  charger):

  ![The network pupil driving omni5 in MuJoCo through the home flat for six hours, docking and sleeping on the charging mats](gaits/pupil-mats-life1.gif)
- **Knowing where it is, and how sure.** One Kalman filter over the robot's position, its heading's error and every
  mat it has seen (landmark SLAM, `spider/mat_slam.py`) holds the position to 9 cm after two hours instead of 41,
  with the camera's real errors in bearing and distance, and drops the mats it imagined. The lives lost to the drift
  and to being stuck against a chair come back: 34 deaths of 1280 instead of 74 and 63, as many as with the true
  position (exp260). Its claimed spread is honest: 97 % of the true positions lie inside its 95 % ellipse. With the
  real robot's step 5 % too long it learns the scale too (deaths 120 → 48, exp261). Left
  without the filter (dead at 45 min, the walls doubled, a doorway closed by a wall that is not there), right with it:

  ![The maps of one arena without the mat filter (at its death) and with it (at two hours)](films/exp260-maps-a2000118.jpg)

## The gaits to use

| Gait | What it does | On the robot |
|---|---|---|
| `gaits/mod5.npz` | walks forward, smoothly | `robot/walk_brain.py gaits/mod5.npz 4` |
| `gaits/turn3.npz` | walks forward, turning left or right on command | `robot/walk_brain.py gaits/turn3.npz 4 turn=L` |
| `gaits/omni3.npz` | any way on command: turn, forward and sideways from -1 to 1 | `robot/walk_brain.py gaits/omni3.npz 6 turn=0 ahead=1,-1,0 aside=0,0,1` |
| `gaits/omni4.npz` | omni3 trained on: 5–18 % better in MuJoCo, not yet tried on the robot | `robot/walk_brain.py gaits/omni4.npz 6 turn=0 ahead=1,-1,0 aside=0,0,1` |
| `gaits/omni5.npz` | omni4 retrained for the servos as measured, on 3 cm bumps: in that MuJoCo 0.78 against omni4's 0.13, feet slide half as much; on the robot 0.75 m in 4 s forward (MuJoCo 0.80) | `robot/walk_brain.py gaits/omni5.npz 6 turn=0 ahead=1,-1,0 aside=0,0,1` |

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spider.check
```

`spider.check` writes `spiderpi_pro.xml`, checks that the robot stands and that the stock gait of the SDK moves it,
and renders `stand.png` and `walk.png`. Evolving a gait and watching it:

```
.venv/bin/python -m spider.evolve --run runs/mod1 --brain modular --hidden 8 --generations 2000 --population 48 --episodes 4
.venv/bin/python -m spider.show runs/mod1/champion.npz
```

## More

The [wiki](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki) has the details and every experiment with its numbers: the [model](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Model), matching it to
[the real robot](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/The-real-robot), [evolving gaits](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Evolving-gaits), [walking on
command](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Walking-on-command), the [flat world](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Flat-world), evolving on a [GPU](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/GPU), the [goals and
plan](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Goals-and-plan) and [powering the robot](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/Power-supply) for long experiments. Ideas for later are
[issues](https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/issues).

## Acknowledgements

Thanks to [Hiwonder](https://www.hiwonder.com) for the CAD assembly of the SpiderPi Pro, used to check the model.
