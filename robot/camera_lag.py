#!/usr/bin/env python3
"""
Measures how late the claw camera shows the world: the robot stands and twists its body in place in sharp jerks (all
coxae turn together, the feet stay), while one thread reads the camera and stamps every frame with the time read()
returned it, and the main loop reads the gyro, both on the robot's clock. The gyro's yaw rate is taken as the truth; the
camera's lag is how much its own turn rate (the image's sideways shift from frame to frame) trails it. Runs on the robot
(stop the Hiwonder service first: sudo systemctl stop spiderpi), the analysis anywhere:

    python3 camera_lag.py [degrees=12] [jerks=8] [out=camera_lag.npz] [width=640] [nocam] [hold]
    python robot/camera_lag.py analyse camera_lag.npz

The arm is held where it is, so point the camera at a scene with detail (not a bare wall) before starting.
"""
import sys
import threading
import time

import numpy as np

SIZE = (160, 120)
PAUSE = 1.2


def camera_thread(frames, times, stop, width=0):
    import cv2
    camera = cv2.VideoCapture(0)
    if width:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, width * 3 // 4)
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if ok:
                times.append(time.time())
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA))
    finally:
        camera.release()


def record(degrees=12.0, jerks=8, out="camera_lag.npz", camera=True, hold=False, width=0):
    sys.path.append("/home/pi/spiderpi")
    from common.ros_robot_controller_sdk import Board
    from spider.model import stand_pose
    from walk_brain import command, finish, imu, stand_up

    board = Board()
    board.enable_reception()
    time.sleep(0.5)
    frames, frame_times, stop = [], [], threading.Event()
    thread = threading.Thread(target=camera_thread, args=(frames, frame_times, stop, width), daemon=True)
    gyro, moves = [], []
    bias = stand_up(board)
    stand = np.array(stand_pose())
    try:
        if camera:
            thread.start()
            time.sleep(2.0)
        sides = [1, -1] * jerks
        start = time.time()
        for k, side in enumerate(sides + [0]):
            pose = stand.copy()
            pose[:, 0] += side * np.radians(degrees)
            moves.append(time.time())
            command(board, pose.ravel(), 0.05)
            end = start + (k + 1) * PAUSE
            while time.time() < end:
                sample = imu(board, 0.02)
                if sample is not None:
                    gyro.append([time.time(), *(sample[3:] - bias)])
                time.sleep(0.002)
    finally:
        stop.set()
        if camera:
            thread.join(2.0)
        finish(board, hold)
    np.savez_compressed(out, gyro=np.array(gyro), moves=np.array(moves), frame_times=np.array(frame_times),
                        frames=np.array(frames, np.uint8) if frames else np.zeros((0, SIZE[1], SIZE[0]), np.uint8),
                        degrees=degrees)
    rate = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0
    print(f"{len(gyro)} gyro samples, {len(frame_times)} frames ({rate:.1f} fps), written to {out}")


def image_shift(a, b):
    """How many pixels the image moved sideways from a to b, by phase correlation."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * window)
    fb = np.fft.fft2((b - b.mean()) * window)
    cross = fa.conj() * fb
    peak = np.fft.ifft2(cross / (np.abs(cross) + 1e-9)).real
    x = np.unravel_index(peak.argmax(), peak.shape)[1]
    return float(x if x < peak.shape[1] / 2 else x - peak.shape[1])


def field_of_view(gyro_times, yaw, moves, frame_times, frames):
    """The camera's horizontal field of view (degrees): how far the body turned between the still frames before two
    jerks, by the gyro, against how far the image moved."""
    turned = np.concatenate([[0], np.cumsum(yaw[1:] * np.diff(gyro_times))])
    ratios = []
    for a, b in zip(moves[:-1], moves[1:]):
        i, j = np.searchsorted(frame_times, a) - 1, np.searchsorted(frame_times, b) - 1
        shift = image_shift(frames[i].astype(float), frames[j].astype(float)) if i >= 0 else 0
        if shift:
            ratios.append(abs((np.interp(frame_times[j], gyro_times, turned)
                               - np.interp(frame_times[i], gyro_times, turned)) / shift))
    return float(np.median(ratios)) * frames.shape[2]


def lag(gyro_times, yaw_rate, frame_times, frames):
    """The camera's lag (s) and the correlation at it: the camera's turn rate, each frame-to-frame shift placed at the
    middle of its interval, against the gyro's, over lags from -0.2 to 1 s."""
    shifts = np.array([image_shift(a.astype(float), b.astype(float)) for a, b in zip(frames[:-1], frames[1:])])
    middles = (frame_times[:-1] + frame_times[1:]) / 2
    seen = shifts / np.diff(frame_times)
    best = (-2.0, 0.0)
    for d in np.arange(-0.2, 1.0, 0.005):
        truth = np.interp(middles - d, gyro_times, yaw_rate)
        best = max(best, (abs(np.corrcoef(seen, truth)[0, 1]), d))
    return best[1], best[0]


def bounds(gyro_times, yaw_rate, moves, frame_times, frames, turning=30, moved=5):
    """The camera's lag (s) bounded by each jerk: the body starts turning (the gyro passes turning degrees a second) at
    some time; the last frame still showing the scene unmoved was taken before it, the first one moved after it. So the
    lag is at least the still one's arrival after the onset, and at most the moved one's. Medians over the jerks."""
    shifts = np.array([image_shift(a.astype(float), b.astype(float)) for a, b in zip(frames[:-1], frames[1:])])
    low, high = [], []
    for move in moves[:-1]:
        turned = np.flatnonzero((gyro_times > move) & (np.abs(yaw_rate) > turning))
        first = np.flatnonzero((frame_times[1:] > move) & (np.abs(shifts) >= moved))
        if len(turned) and len(first) and frame_times[first[0] + 1] - move < PAUSE / 2:
            onset = gyro_times[turned[0]]
            low.append(frame_times[first[0]] - onset)
            high.append(frame_times[first[0] + 1] - onset)
    return float(np.median(low)), float(np.median(high)), len(low)


def analyse(path):
    saved = np.load(path)
    gyro, frame_times, frames = saved["gyro"], saved["frame_times"], saved["frames"]
    # The board's z is up: its gyro about z is the yaw rate.
    times, yaw = gyro[:, 0], gyro[:, 3]
    print(f"yaw rate peaks at {np.abs(yaw).max():.0f} degrees a second; gyro sampled at "
          f"{(len(times) - 1) / (times[-1] - times[0]):.0f} Hz")
    if len(frames) < 10:
        print("no camera frames")
        return
    gaps = np.diff(frame_times)
    print(f"camera: {len(frames)} frames, {1 / gaps.mean():.1f} fps (gaps {gaps.min() * 1000:.0f}-"
          f"{gaps.max() * 1000:.0f} ms)")
    print(f"its horizontal field of view is {field_of_view(times, yaw, saved['moves'], frame_times, frames):.0f} degrees")
    low, high, n = bounds(times, yaw, saved["moves"], frame_times, frames)
    print(f"the camera's lag is {low * 1000:.0f}-{high * 1000:.0f} ms (medians over {n} jerks)")
    d, r = lag(times, yaw, frame_times, frames)
    print(f"the camera's turn rate correlates best with the gyro's {d * 1000:.0f} ms before (correlation {r:.2f}; "
          f"rough, as each frame-to-frame shift is spread over its interval)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyse"]:
        analyse(sys.argv[2])
    else:
        options = sys.argv[1:]
        given = dict(o.split("=", 1) for o in options if "=" in o)
        record(float(given.get("degrees", 12)), int(given.get("jerks", 8)), given.get("out", "camera_lag.npz"),
               "nocam" not in options, "hold" in options, int(given.get("width", 0)))
