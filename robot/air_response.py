"""Exp386. Identify the shared command response on one raised-leg recording only."""
import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

import cma
import mujoco
from mujoco import rollout
from numba import njit
import numpy as np

from robot.mat_replay import write
from robot.return_body import pulses
from robot.sim_robot import B, K, SERVOS
from spider import model

DT = .002
STAMP_HZ = 10000
PER_STEP = round(DT * STAMP_HZ)
BASE = (round(model.SERVO_DELAY / DT), model.SERVO_SPEED, model.SERVO_TAU)
CAPTURES = Path("robot/captures")


@dataclass
class Segment:
    first: int
    leg: int
    sent_tick: np.ndarray
    target: np.ndarray
    read_tick: np.ndarray
    joint: np.ndarray
    angle: np.ndarray


def segments(log):
    t, move, angles = map(np.asarray, zip(*log["commands"]))
    r, joints, measured = np.asarray(log["reads"]).T
    # The log stamps wall time to 0.1 ms. Float subtraction can defer an exact tick.
    t, r = (np.rint(v * STAMP_HZ).astype(np.int64) for v in (t, r))
    if log["servos"] != SERVOS or np.any(np.diff(t) <= 0) or np.any(np.diff(r) <= 0):
        raise ValueError("unexpected servo order or clocks")
    targets = (pulses(angles) - B) / K
    ids = np.flatnonzero(move == .04)
    for group in np.split(ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(t[ids]) > .080 * STAMP_HZ)) + 1):
        if len(group) < 2 or np.ptp(t[group]) < 3 * STAMP_HZ:
            continue
        moving = np.flatnonzero(np.ptp(angles[group], axis=0) > .01)
        if len(moving) != 3 or not np.array_equal(moving, 3 * (moving[0] // 3) + np.arange(3)):
            continue
        start = t[group[0]]
        end = t[group[-1] + 1]
        keep = (r >= start + STAMP_HZ // 2) & (r < end)
        if not np.array_equal(np.unique(joints[keep]), moving):
            raise ValueError("read a different leg")
        sent = (t[group] - start + PER_STEP - 1) // PER_STEP
        read = np.rint((r[keep] - start) / PER_STEP).astype(int)
        yield Segment(group[0], moving[0] // 3, sent, targets[group][:, moving],
                      read, joints[keep].astype(int) % 3, measured[keep])


def recording(seed):
    folder = "servo" if seed <= 2 else "heat"
    path, = (CAPTURES / f"{folder}-20261209").glob(f"excite-seed{seed}*.json.gz")
    with gzip.open(path) as f:
        log = json.load(f)
    result = list(segments(log))
    if log["seed"] != seed or len(result) != (14, 14, 16, 15, 17)[seed - 1]:
        raise ValueError(f"unexpected recording {path}")
    return result


def isolated():
    # The legs differ in horizontal mounting pose and pulse calibration, not dynamics.
    xml = ElementTree.fromstring(model.build_xml())
    body = xml.find("worldbody/body")
    xml.find("worldbody")[:] = [body.find("body")]
    xml.find("actuator")[:] = xml.find("actuator")[:3]
    for name in ("sensor", "contact"):
        xml.remove(xml.find(name))
    m = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    if m.opt.timestep != DT or m.nq != 3 or m.nu != 3:
        raise ValueError("expected the three-joint leg")
    return m


@njit(cache=True)
def controls(sent, targets, steps, delay, speed, tau):
    angle = targets[0].copy()
    out = np.empty((steps, 3))
    k = 0
    for j in range(steps):
        while k + 1 < len(sent) and sent[k + 1] <= j - delay:
            k += 1
        for i in range(3):
            change = (targets[k, i] - angle[i]) * min(1., DT / tau)
            angle[i] += max(-speed * DT, min(speed * DT, change))
            out[j, i] = angle[i]
    return out


class Bench:
    def __init__(self, samples):
        self.samples = samples
        self.m = isolated()
        self.d = mujoco.MjData(self.m)
        self.steps = max(s.read_tick[-1] for s in samples) + 1
        self.initial = np.array([np.r_[0., s.target[0], 0., 0., 0.] for s in samples])

    def replay(self, params):
        targets = np.stack([controls(s.sent_tick, s.target, self.steps, *params) for s in self.samples])
        states, _ = rollout.rollout(self.m, self.d, self.initial, targets)
        if not np.allclose(states[:, -1, 0], self.steps * DT, atol=1.e-10, rtol=0.):
            raise ValueError("incomplete rollouts")
        return states[:, :, 1:4]

    def loss(self, params):
        return np.mean([mse(s, angles, 0) for s, angles in zip(self.samples, self.replay(params), strict=True)])


def mse(s, angles, shift):
    # Rollout row zero contains the state after the first 2 ms step.
    rows = s.read_tick + shift - 1
    return np.mean((s.angle - angles[rows, s.joint]) ** 2)


def fit(out):
    out.mkdir(parents=True, exist_ok=False)
    bench = Bench(recording(1))
    low = np.array([0., .6 * BASE[1], .010])
    span = np.array([20., 1.5 * BASE[1], .060]) - low
    search = cma.CMAEvolutionStrategy((BASE - low) / span, .22,
                                      dict(bounds=[0., 1.], seed=386, popsize=8, verbose=-9))
    trials = []

    def evaluate(params):
        delay, speed, tau = params
        p = (round(delay), speed, tau)
        loss = bench.loss(p)
        trials.append(dict(delay=p[0], speed=speed, tau=tau, mse=loss))
        return loss

    evaluate(BASE)
    for _ in range(24):
        population = search.ask()
        search.tell(population, [evaluate(low + x * span) for x in population])
    write(out / "fit.tsv", trials)
    best = min(trials, key=lambda r: r["mse"])
    (out / "response.json").write_text(json.dumps(best, indent=2) + "\n")
    print("Seed 1:", trials[0], "->", best)


def fitted(out):
    p = json.loads((out / "response.json").read_text())
    return p["delay"], p["speed"], p["tau"]


def evaluate_air(out):
    fit_params = fitted(out)
    segments_table, table = [], []
    for seed in range(1, 6):
        bench = Bench(recording(seed))
        still = np.broadcast_to(bench.initial[:, None, 1:4], (len(bench.samples), bench.steps, 3))
        for name, paths in (("still", still), ("current", bench.replay(BASE)), ("fit", bench.replay(fit_params))):
            for shift in (0, -1, 1):
                values = []
                for s, angles in zip(bench.samples, paths, strict=True):
                    values.append(mse(s, angles, shift))
                    segments_table.append(dict(seed=seed, method=name, shift_ms=2 * shift, first=s.first,
                                               leg=s.leg, n=len(s.angle), rms_deg=np.degrees(np.sqrt(values[-1]))))
                table.append(dict(seed=seed, method=name, shift_ms=2 * shift, segments=len(values),
                                  rms_deg=np.degrees(np.sqrt(np.mean(values)))))
    write(out / "segments.tsv", segments_table)
    write(out / "air.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "score"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (fit if args.mode == "fit" else evaluate_air)(args.out)
