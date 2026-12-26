#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: how long the battery lasts, and what each way of moving costs, for the flat world's battery
(wiki, Flat world: drain 1 + 0.30 turn² + 0.87 forward² + 0.55 sideways² treading, lying 0.3, none of it measured).
Stop the Hiwonder service first: sudo systemctl stop spiderpi.

    python3 battery_session.py gaits/omni5.npz [stop=11.1] [hot=70] [cycles=0] [scale=1] [rest=120] [walks=2]
        [out=battery_session.json]

The robot has no current sensor, so the battery's voltage tells it twice over. Under a load the voltage sags by the
current times the pack's resistance: the sag of each way of moving against lying is its current, in one unit. And
across a cycle the voltage falls by what the cycle took: walking cycles and lying ones, taken in turn at the same
charge, give the walking's drain against the lying's. Cycles go walks walk cycles (2), then a rest:

- walk: lies released LIE s (the voltage recovering, then at rest), reads every servo's temperature and voltage,
  stands STAND s holding (the gyro's bias taken at its end), then the moves of MOVES: turns left and right, treads,
  forward and back, aside left and right, each at full command. The turn in all but the turns holds the heading the
  stand began with (by the gyro), so forward and back, left and right bring it back near where it stood. Forward ends
  early when the sonar reads under NEAR m, and back walks until the sonar reads where forward began (at most
  BACK_LONGER times as long), so the robot does not creep away. Facing a wall 1.5-2 m away, the sonar's
  ranges walking forward give the speed forward against the voltage.
- rest: lies released rest s (120), reads the servos. A long rest (900) lets the voltage settle after walking, so its
  tail shows what lying alone takes.

The voltage, the CPU's temperature and the gyro (lying, its bias wandering with temperature) are logged every second,
the sonar as the walk reads it, and per move each leg servo's mean tracking error (pulses read against commanded):
a servo wearing out tracks worse. It stops when the voltage after lying falls to stop (V), after cycles cycles if
given, or on Ctrl-C, lying down in every case; while any leg servo is at hot °C or more it lies released until all
are 10 below (the arm holds its pose lying, warming to 60-65 °C, and would not cool so). scale shortens every
segment (for a check in robot/sim_robot.py). The log is written after every segment.
"""
import json
import math
import sys
import time

import numpy as np
from smbus2 import SMBus

import sonar_probe
import walk_brain
from gyro_session import MIN_TURN, cpu_temperature
from servo_temps import SERVOS as ALL_SERVOS
from servo_temps import read as read_temp
from walk_brain import Board

LIE, REST, STAND = 40.0, 120.0, 20.0
# (name, seconds, turn, forward, sideways); turn None holds the heading.
MOVES = [("turn_left", 10.0, 1.0, 0.0, 0.0), ("turn_right", 10.0, -1.0, 0.0, 0.0), ("tread", 15.0, None, 0.0, 0.0),
         ("forward", 8.0, None, 1.0, 0.0), ("back", 8.0, None, -1.0, 0.0), ("left", 8.0, None, 0.0, 1.0),
         ("right", 8.0, None, 0.0, -1.0)]
NEAR = 0.4
# Ranges this far or more are missed echoes; back walks at most this much longer than forward did.
FAR, BACK_LONGER = 3.0, 1.5
HOLD_GAIN = 2.0  # turn command per radian off the heading
SETTLED = 10.0  # the last seconds of lying give the voltage at rest


def volts(board):
    """The battery (V) as the board last sent it, or None: no waiting, it is read inside the walk's periods."""
    value = board.get_battery()
    return value / 1000 if value else None


def servo_vin(board, servo, tries=3):
    reader = getattr(board, "bus_servo_read_vin", None)
    for _ in range(tries if reader else 0):
        value = reader(servo)
        if value:
            return int(value[0])
        time.sleep(0.01)
    return None


class Session:
    def __init__(self, board, brain, bus, out, scale):
        self.board, self.brain, self.bus, self.out, self.scale = board, brain, bus, out, scale
        self.start = time.time()
        self.log = {"started": self.start, "seconds": [], "segments": [], "servos": [], "moves": MOVES,
                    "lie": LIE, "rest": REST, "stand": STAND}
        self.cycle, self.mode, self.heading, self.bias = 0, "", 0.0, np.zeros(3)
        self.began_at = None

    def save(self):
        with open(self.out, "w") as f:
            json.dump(self.log, f)

    def second(self, gyro=None, reading=None):
        self.log["seconds"].append([round(time.time() - self.start, 2), self.cycle, self.mode, volts(self.board),
                                    cpu_temperature(), None if gyro is None else np.round(gyro, 4).tolist(), reading])

    def segment(self, name, began, **extra):
        self.log["segments"].append({"cycle": self.cycle, "name": name, "start": round(began - self.start, 2),
                                     "end": round(time.time() - self.start, 2), **extra})
        self.save()

    def lie(self, name, seconds):
        """Lies released for the seconds, a reading a second; returns the voltage at rest (median of the last
        SETTLED s)."""
        self.mode, began = name, time.time()
        walk_brain.lie_down(self.board)
        rows = []
        while time.time() - began < seconds * self.scale:
            tick = time.time()
            self.board.get_imu()
            sample = walk_brain.imu(self.board, 0.05)
            self.second(None if sample is None else sample[3:])
            if self.log["seconds"][-1][3]:
                rows.append((tick, self.log["seconds"][-1][3]))
            time.sleep(max(0.0, 1.0 - (time.time() - tick)))
        settled = [v for t, v in rows if t >= time.time() - SETTLED * self.scale]
        rest = float(np.median(settled)) if settled else None
        self.segment(name, began, rest=rest)
        return rest

    def servos(self):
        began = time.time()
        temps = {s: read_temp(self.board, s) for s in ALL_SERVOS}
        vins = {s: servo_vin(self.board, s) for s in ALL_SERVOS}
        self.log["servos"].append({"cycle": self.cycle, "t": round(began - self.start, 2), "temps": temps,
                                   "vin": vins, "cpu": cpu_temperature(), "battery": volts(self.board)})
        known = [t for t in temps.values() if t is not None]
        legs = [temps[s] for s in walk_brain.SERVOS if temps[s] is not None]
        print(f"cycle {self.cycle}: servos {min(known, default=None)}-{max(known, default=None)} °C, "
              f"battery {volts(self.board)} V", flush=True)
        return max(legs, default=0)

    def stand(self):
        self.mode, began = "stand", time.time()
        walk_brain.stand_up(self.board)
        while time.time() - began < STAND * self.scale - 5:
            tick = time.time()
            self.second()
            time.sleep(max(0.0, 1.0 - (time.time() - tick)))
        self.bias = walk_brain.gyro_bias(self.board, min(5.0, STAND * self.scale))
        self.heading = 0.0
        self.segment("stand", began, bias=self.bias.tolist())

    def move(self, name, seconds, turn, forward, sideways):
        """One move of MOVES; returns how long it walked."""
        self.mode, began = name, time.time()
        state = {"last": None, "second": 0, "ranges": []}

        def on_sample(sample, period):
            now = time.time()
            if sample is not None:
                if state["last"] is not None:
                    self.heading += math.radians(walk_brain.yaw_rate(sample, self.bias)) * (now - state["last"])
                state["last"] = now
            if now - began >= state["second"]:
                state["second"] += 1
                self.second(reading=state["ranges"][-1][1] if state["ranges"] else None)

        def commands(k, reading):
            if k % walk_brain.SONAR_EVERY == 0 and reading is not None:
                state["ranges"].append((round(time.time() - self.start, 3), reading))
            if time.time() - began >= seconds * self.scale:
                return None
            if name == "forward" and reading is not None and reading < NEAR:
                return None
            if name == "forward" and self.began_at is None and reading is not None and reading < FAR:
                self.began_at = reading
            # Back until the sonar reads where forward began (backing faster than forward would creep away).
            if (name == "back" and self.began_at is not None and time.time() - began > 1 and reading is not None
                    and self.began_at <= reading < FAR):
                return None
            if turn is not None:
                return [turn, forward, sideways]
            held = max(-1.0, min(1.0, -HOLD_GAIN * self.heading))
            held = 0.0 if abs(held) < 0.05 else math.copysign(max(abs(held), MIN_TURN), held)
            return [held, forward, sideways]

        log = walk_brain.walk(self.board, self.brain, seconds * self.scale + 1, commands, self.bias,
                              sonar=lambda: sonar_probe.metres(self.bus), on_sample=on_sample)
        walked = time.time() - began
        read = np.array([row[1] for row in log], dtype=float)
        told = np.array([row[2] for row in log], dtype=float)
        error = np.abs(read[2:] - told[1:-1]).mean(axis=0).round(2).tolist() if len(log) > 3 else None
        self.segment(name, began, walked=round(walked, 2), ranges=state["ranges"], tracking=error,
                     heading_deg=round(math.degrees(self.heading), 1))
        return walked

    def walk_cycle(self):
        self.stand()
        times = {}
        for name, seconds, turn, forward, sideways in MOVES:
            if name == "forward":
                self.began_at = None
            if name == "back":
                seconds = BACK_LONGER * times["forward"] / self.scale
            times[name] = self.move(name, seconds, turn, forward, sideways)
            # Each walk ends standing still: a breath between moves, as in the stand.
            walk_brain.command(self.board, np.array(walk_brain.stand_pose()).ravel(), 0.3)
            time.sleep(0.4)

    def run(self, stop, hot, cycles, rest_seconds=REST, walks=2):
        pattern = ("walk",) * walks + ("rest",)
        self.log["pattern"], self.log["rest"] = pattern, rest_seconds
        while True:
            kind = pattern[self.cycle % len(pattern)]
            rest = self.lie("lie" if kind == "walk" else "rest", LIE if kind == "walk" else rest_seconds)
            hottest = self.servos()
            print(f"cycle {self.cycle} ({kind}): {rest} V at rest, {(time.time() - self.start) / 60:.1f} min",
                  flush=True)
            if rest is not None and rest <= stop:
                self.log["stopped"] = f"{rest} V at rest"
                break
            if cycles and self.cycle >= cycles:
                self.log["stopped"] = f"{cycles} cycles"
                break
            while hottest >= hot:
                print(f"servos at {hottest} °C: cooling", flush=True)
                self.lie("cool", 60)
                hottest = self.servos()
                if hottest < hot - 10:
                    break
            if kind == "walk":
                self.walk_cycle()
            self.cycle += 1


def main(path, stop=11.1, hot=70, cycles=0, scale=1.0, out="battery_session.json", rest=REST, walks=2):
    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    session = Session(board, walk_brain.load_brain(path), SMBus(1), out, scale)
    try:
        session.run(stop, hot, cycles, rest, walks)
    except KeyboardInterrupt:
        session.log["stopped"] = "Ctrl-C"
        print("stopped", flush=True)
    finally:
        walk_brain.lie_down(board)
        session.log["ended"] = time.time()
        session.save()
    print(f"{(time.time() - session.start) / 60:.1f} min, {session.cycle} cycles: {session.log.get('stopped')}")


if __name__ == "__main__":
    given = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], float(given.get("stop", 11.1)), float(given.get("hot", 70)), int(given.get("cycles", 0)),
         float(given.get("scale", 1)), given.get("out", "battery_session.json"), float(given.get("rest", REST)),
         int(given.get("walks", 2)))
