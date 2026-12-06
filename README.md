# Evolved SpiderPi Pro hexapod brain

An attempt to evolve the behaviour of a real [Hiwonder SpiderPi Pro](https://github.com/Hiwonder/SpiderPi-Pro) hexapod
in simulation, with the approach of [evolved-robocode-robot](https://github.com/yaskovdev/evolved-robocode-robot):
an evolved neural network, then transfer to the real robot.

## Model

`spider/model.py` builds an approximate [MuJoCo](https://mujoco.org) model: 18 position-controlled servos (LX-224HV,
1.96 N*m), IMU, ultrasonic range finder, foot contacts. Known: the total mass (3.1 kg) and the default stand of the
Hiwonder SDK. Guessed, to measure on the real robot: segment lengths, hip positions, part masses, servo dynamics. The
arm is only a mass on the body so far.

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spider.check
```

`spider.check` writes `spiderpi_pro.xml`, checks that the robot stands and that a plain tripod gait moves it, and
renders `stand.png` and `walk.png`.
