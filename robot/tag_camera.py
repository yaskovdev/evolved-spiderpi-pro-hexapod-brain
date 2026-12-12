#!/usr/bin/env python3
"""
The robot's camera as the forager sees it (spider/forage2d.py): the AprilTags (family tag36h11) in view, each as its id,
bearing (radians, left positive) and distance (m), from the tag's size in the image. A background thread keeps reading
frames, so the walking loop never waits for the camera.

    python3 tag_camera.py [10] [fov=73] [size=0.16]

prints what the camera sees every half second for the seconds: hold a tag in front of it at known distances and angles
to check fov (the horizontal field of view, degrees) and size (the tag's black square, m).

Detectors, the first that imports: pupil_apriltags or dt_apriltags, apriltag (Hiwonder's images), OpenCV's aruco.
"""
import math
import sys
import threading
import time

import cv2
import numpy as np

# The camera's horizontal field of view: a 3.5 cm tag measured 37.5 cm away read 0.46 m with 62 (2026-12-12).
FOV = 73.0
SIZE = 0.16


def detector():
    """A function from a grey image to [(id, corners 4x2)]."""
    for name in ("pupil_apriltags", "dt_apriltags"):
        try:
            module = __import__(name)
            d = module.Detector(families="tag36h11")
            return name, lambda grey: [(r.tag_id, np.asarray(r.corners, float)) for r in d.detect(grey)]
        except Exception:
            pass
    try:
        import apriltag

        d = apriltag.Detector(apriltag.DetectorOptions(families="tag36h11"))
        return "apriltag", lambda grey: [(r.tag_id, np.asarray(r.corners, float)) for r in d.detect(grey)]
    except Exception:
        pass
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "ArucoDetector"):
        d = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        find = d.detectMarkers
    else:
        parameters = cv2.aruco.DetectorParameters_create()
        find = lambda grey: cv2.aruco.detectMarkers(grey, dictionary, parameters=parameters)  # noqa: E731

    def detect(grey):
        corners, ids, _ = find(grey)
        return [] if ids is None else [(int(i), np.asarray(c, float).reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]

    return "cv2.aruco", detect


def located(corners, width, fov=FOV, size=SIZE):
    """A tag's bearing (radians, left positive) and distance (m) from its corners in an image this wide (pixels), by
    the pinhole camera: the focal length from the field of view, the distance from the tag's height in the image (the
    vertical edges keep their length when the tag is turned about the vertical)."""
    f = width / 2 / math.tan(math.radians(fov) / 2)
    centre = corners.mean(axis=0)
    x = centre[0] - width / 2
    bearing = -math.atan2(x, f)
    edges = np.roll(corners, -1, axis=0) - corners
    upright = np.argsort(np.abs(edges[:, 0]) / np.maximum(np.linalg.norm(edges, axis=1), 1e-9))[:2]
    height = np.linalg.norm(edges[upright], axis=1).mean()
    distance = size * math.hypot(f, x) / max(height, 1.0)
    return bearing, distance


class TagCamera:
    """The latest frame's tags, [(id, bearing, distance)], and when that frame was taken."""

    def __init__(self, device=0, fov=FOV, size=SIZE, width=640, height=480, scale=1):
        """scale: enlarges the frame before detecting, for small or far tags (2: a 3.5 cm tag to about 1.2 m, not 0.8)."""
        self.fov, self.size, self.scale = fov, size, scale
        self.capture = cv2.VideoCapture(device)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.name, self.detect = detector()
        self.latest, self.taken, self.frames = [], 0.0, 0
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.05)
                continue
            taken = time.time()
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.scale != 1:
                grey = cv2.resize(grey, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
            width = grey.shape[1]
            self.latest = [(i, *located(c, width, self.fov, self.size)) for i, c in self.detect(grey)]
            self.taken = taken
            self.frames += 1

    def tags(self):
        return list(self.latest)

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.capture.release()


def main(seconds=10.0, fov=FOV, size=SIZE):
    camera = TagCamera(fov=fov, size=size)
    print(f"detector: {camera.name}", flush=True)
    start = time.time()
    try:
        while time.time() - start < seconds:
            time.sleep(0.5)
            seen = ", ".join(f"tag {i}: {math.degrees(b):+.0f}° {d:.2f} m" for i, b, d in camera.tags()) or "nothing"
            print(f"{time.time() - start:5.1f} s ({camera.frames} frames): {seen}", flush=True)
    finally:
        camera.close()


if __name__ == "__main__":
    plain = [a for a in sys.argv[1:] if "=" not in a]
    given = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:] if "=" in a}
    main(float(plain[0]) if plain else 10.0, given.get("fov", FOV), given.get("size", SIZE))
