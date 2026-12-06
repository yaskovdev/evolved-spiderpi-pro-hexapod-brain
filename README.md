# Evolved SpiderPi Pro hexapod brain

An attempt to evolve the behaviour of a real [Hiwonder SpiderPi Pro](https://github.com/Hiwonder/SpiderPi-Pro) hexapod
in simulation, with the approach of [evolved-robocode-robot](https://github.com/yaskovdev/evolved-robocode-robot):
an evolved neural network, then transfer to the real robot.

![The model walking with a plain tripod gait](spider.gif)

## Model

`spider/model.py` builds an approximate [MuJoCo](https://mujoco.org) model: 18 position-controlled servos (LX-224HV,
1.96 N*m), IMU, ultrasonic range finder, foot contacts. Known: the total mass (3.1 kg), the default stand of the
Hiwonder SDK, the leg segment lengths (44.6, 75, 126.5 mm) and the hip mounts (from
[chenpeiting/spider](https://github.com/chenpeiting/spider)). Guessed, to measure on the real robot: part masses, servo
dynamics. The
arm is only a mass on the body so far.

## Goals

To live on its own, the robot needs motivation. Candidates from the research on intrinsic motivation:

- **Homeostasis:** "hunger" grows with time, "food" is coloured blocks it finds with the camera and picks up with the
  arm.
- **Curiosity:** a reward for what it cannot predict yet (Schmidhuber; Oudeyer).
- **Empowerment:** a drive towards states where it can influence more, such as not falling over or getting stuck
  (Klyubin, Polani, Nehaniv; Salge).

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spider.check
```

`spider.check` writes `spiderpi_pro.xml`, checks that the robot stands and that a plain tripod gait moves it, and
renders `stand.png` and `walk.png`. `.venv/bin/python -m spider.gif` records `spider.gif`.
