"""
Runs a robot script (walk_brain.py, wander_robot.py, sonar_probe.py) unchanged on the Mac, against the MuJoCo model
instead of the robot: a fake Hiwonder Board (servos, IMU, battery) and a fake I2C bus with the ultrasonic sensor, both
backed by the model running in real time, in the flat world's arena of a seed. To check a script before a session on
the real robot.

    python robot/sim_robot.py [--seed 1000001] robot/wander_robot.py gaits/wander1.npz gaits/omni3.npz 20
    python robot/sim_robot.py robot/walk_brain.py gaits/omni3.npz 8 sonar
    python robot/sim_robot.py --forage robot/forage_robot.py gaits/forage2.npz gaits/omni3.npz 60

The servos follow their targets as in the simulation of evolution (nominal dead time, speed and lag); the IMU reads in the board's
frame (x right, y forward, z up; g and degrees a second); the sonar casts the flat world's three rays. With --forage the
arena is the foraging world's, with its two tags, and a fake robot/tag_camera.py sees them by the forager's rules in
spider/forage.py (in view, not too slanted, not hidden, sometimes missed). Prints how the model walked at the end.
"""
import argparse
import math
import os
import runpy
import sys
import threading
import time
import types

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from spider import forage2d, world2d  # noqa: E402
from spider.model import SERVO_DELAY, SERVO_SPEED, SERVO_TAU  # noqa: E402
from spider.stock import CALIBRATION  # noqa: E402
from spider.walker import CONTROL_HZ, Walker  # noqa: E402
from spider.wander import arena_xml  # noqa: E402

SERVOS = [s for servos, _, _ in CALIBRATION for s in servos]
K = np.array([k for _, ks, _ in CALIBRATION for k in ks])
B = np.array([b for _, _, bs in CALIBRATION for b in bs])


class Sim:
    """The model, stepped on to the wall clock whenever the robot is asked something."""

    def __init__(self, seed, forage=False):
        arena = None
        if forage:
            arena, tags, normals = forage2d.world([seed])
            self.tags, self.normals = tags[0], normals[0]
            self.rng = np.random.default_rng([seed, 31])
        self.walker = Walker(world=arena_xml(seed, 0.0, arena))
        m, d = self.walker.model, self.walker.data
        self.m, self.d = m, d
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.15
        d.qpos[7:] = self.walker.stand
        d.ctrl[:] = self.walker.stand
        while d.time < 0.5:
            mujoco.mj_step(m, d)
        # A servo released (lie_down) holds again once it is told a position, as the robot's do.
        self.gains, self.biases = m.actuator_gainprm[:, 0].copy(), m.actuator_biasprm[:, 1].copy()
        self.target = self.walker.stand.copy()
        self.command = self.walker.stand.copy()
        self.pending = []
        self.arena = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("arena")}
        self.sonar = m.site("sonar").id
        self.imu = m.site("imu").id
        self.path, self.touched = [], 0.0
        self.t0, self.wall0 = d.time, time.time()
        self.every = round(1 / CONTROL_HZ / m.opt.timestep)
        self.steps = 0
        # A script may read the camera from a thread of its own (drift_test.py): MuJoCo steps one at a time.
        self.lock = threading.RLock()

    def sync(self):
        with self.lock:
            self._sync()

    def _sync(self):
        m, d = self.m, self.d
        max_move = SERVO_SPEED * m.opt.timestep
        lag = min(1.0, m.opt.timestep / SERVO_TAU)
        while d.time - self.t0 < time.time() - self.wall0:
            while self.pending and self.pending[0][0] <= d.time:
                _, i, angle = self.pending.pop(0)
                self.command[i] = angle
            self.target += np.clip((self.command - self.target) * lag, -max_move, max_move)
            d.ctrl[:] = self.target
            mujoco.mj_step(m, d)
            self.steps += 1
            if self.steps % self.every == 0:
                self.path.append(d.qpos[:2].copy())
                if any(d.contact[i].geom1 in self.arena or d.contact[i].geom2 in self.arena for i in range(d.ncon)):
                    self.touched += 1 / CONTROL_HZ

    def range_mm(self):
        self.sync()
        m, d = self.m, self.d
        origin = d.site_xpos[self.sonar]
        forward = d.site_xmat[self.sonar].reshape(3, 3)[:, 2]
        a = math.atan2(forward[1], forward[0])
        best = 5.0
        hit = np.zeros(1, np.int32)
        for ray in world2d.SONAR_RAYS:
            t = mujoco.mj_ray(m, d, origin, np.array([math.cos(a + ray), math.sin(a + ray), 0.0]),
                              np.array([0, 1, 0, 0, 0, 0], np.uint8), 1, -1, hit)
            if t >= 0:
                best = min(best, t)
        return int(round(best * 1000))

    def tags_seen(self, fov, posed=False):
        """The tags the camera at the head sees: [(id, bearing, distance)]; posed: also each tag's normal (radians, in
        the robot's frame), as tag_camera.posed gives it."""
        with self.lock:
            return self._tags_seen(fov, posed)

    def _tags_seen(self, fov, posed=False):
        self.sync()
        m, d = self.m, self.d
        origin = d.site_xpos[self.sonar]
        forward = d.site_xmat[self.sonar].reshape(3, 3)[:, 2]
        a = math.atan2(forward[1], forward[0])
        eye = origin[:2] + (forage2d.CAMERA_X - world2d.SONAR_X) * np.array([math.cos(a), math.sin(a)])
        hit = np.zeros(1, np.int32)
        seen = []
        for i, (t, n) in enumerate(zip(self.tags, self.normals)):
            v = t - eye
            distance = float(np.linalg.norm(v))
            bearing = (math.atan2(v[1], v[0]) - a + math.pi) % (2 * math.pi) - math.pi
            if (abs(bearing) >= math.radians(fov) / 2 or distance >= 3.0
                    or -(v @ n) / distance <= math.cos(forage2d.SLANT) or self.rng.random() < forage2d.MISS):
                continue
            blocked = mujoco.mj_ray(m, d, np.array([*eye, origin[2]]), np.array([*(v / distance), 0.0]),
                                    np.array([0, 1, 0, 0, 0, 0], np.uint8), 1, -1, hit)
            if 0 <= blocked < distance - 0.05:
                continue
            seen.append((i, bearing, distance) + ((math.atan2(n[1], n[0]) - a,) if posed else ()))
        return seen

    def summary(self):
        self.sync()
        path = np.array(self.path)
        if len(path) < 2:
            return "the model did not move"
        cells = {tuple(((q + 2.0) / world2d.CELL).astype(int)) for q in path}
        late = (self.d.time - self.t0) - (time.time() - self.wall0)
        return (f"model: walked {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.2f} m, visited "
                f"{len(cells) * world2d.CELL ** 2:.2f} m², touched the arena {self.touched:.1f} s, ended at "
                f"({path[-1][0]:.2f}, {path[-1][1]:.2f}) m, height {self.d.qpos[2]:.3f} m"
                + (f"; the simulation lagged {-late:.2f} s behind the clock" if late < -0.05 else ""))


class FakeBoard:
    sim = None

    def enable_reception(self):
        pass

    def bus_servo_set_position(self, seconds, positions):
        self.sim.sync()
        for servo, pulse in positions:
            # The arm (servos 21-25) is not in the model.
            if servo not in SERVOS:
                continue
            i = SERVOS.index(servo)
            self.sim.m.actuator_gainprm[i, 0], self.sim.m.actuator_biasprm[i, 1] = self.sim.gains[i], self.sim.biases[i]
            self.sim.pending.append((self.sim.d.time + SERVO_DELAY, i, (pulse - B[i]) / K[i]))

    def bus_servo_read_position(self, servo):
        time.sleep(0.002)
        self.sim.sync()
        if servo not in SERVOS:
            return [500]
        i = SERVOS.index(servo)
        return [int(round(K[i] * self.sim.d.qpos[7 + i] + B[i]))]

    def bus_servo_enable_torque(self, servo, enable):
        if enable and servo in SERVOS:
            i = SERVOS.index(servo)
            self.sim.m.actuator_gainprm[i, 0] = 0
            self.sim.m.actuator_biasprm[i, 1] = 0

    def get_imu(self):
        self.sim.sync()
        m, d = self.sim.m, self.sim.d
        a = d.sensordata[m.sensor("accelerometer").adr[0]:][:3] / 9.81
        g = np.degrees(d.sensordata[m.sensor("gyro").adr[0]:][:3])
        # The body's x forward, y left, z up; the board's x right, y forward, z up.
        return (-a[1], a[0], a[2], -g[1], g[0], g[2])

    def get_battery(self):
        return 12000

    def bus_servo_read_vin(self, servo):
        return [12000]

    def bus_servo_read_temp(self, servo):
        return [30]


class FakeMessage(list):
    pass


def fake_smbus():
    module = types.ModuleType("smbus2")

    class i2c_msg:
        @staticmethod
        def write(address, data):
            return None

        @staticmethod
        def read(address, n):
            return FakeMessage([0] * n)

    class SMBus:
        def __init__(self, bus):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def i2c_rdwr(self, message):
            if isinstance(message, FakeMessage):
                message[:] = list(FakeBoard.sim.range_mm().to_bytes(2, "little"))

        def close(self):
            pass

    module.SMBus, module.i2c_msg = SMBus, i2c_msg
    return module


def fake_tag_camera():
    module = types.ModuleType("tag_camera")
    module.FOV, module.SIZE = 73.0, 0.16

    class TagCamera:
        name = "MuJoCo"

        def __init__(self, device=0, fov=module.FOV, size=module.SIZE, **kwargs):
            self.fov, self.size = fov, size

        def tags(self):
            return FakeBoard.sim.tags_seen(self.fov)

        frames = hits = 0
        frame = None  # no pictures: a client that asks for frames gets none

        def poses(self, within=0.0):
            return FakeBoard.sim.tags_seen(self.fov, posed=True)

        def close(self):
            pass

    module.TagCamera = TagCamera
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1_000_001)
    parser.add_argument("--forage", action="store_true")
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    FakeBoard.sim = Sim(args.seed, args.forage)
    sdk = types.ModuleType("common.ros_robot_controller_sdk")
    sdk.Board = FakeBoard
    sys.modules["common"] = types.ModuleType("common")
    sys.modules["common.ros_robot_controller_sdk"] = sdk
    sys.modules["smbus2"] = fake_smbus()
    if args.forage:
        sys.modules["tag_camera"] = fake_tag_camera()
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.script)))
    sys.argv = [args.script] + args.args
    try:
        runpy.run_path(args.script, run_name="__main__")
    finally:
        print(FakeBoard.sim.summary())


if __name__ == "__main__":
    main()
