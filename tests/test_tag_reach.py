"""robot/tag_reach.py on frames of a tag drawn by the pinhole camera: python -m pytest tests/test_tag_reach.py."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robot"))
import print_tag  # noqa: E402
import tag_camera  # noqa: E402
import tag_reach  # noqa: E402
from spider.forage2d import CAMERA_X  # noqa: E402
from spider.world2d import SONAR_X  # noqa: E402


def frame(distance, slant, size=tag_camera.SIZE, fov=tag_camera.FOV, width=640, height=480, fine=4):
    """A grey frame of tag 3 (tag36h11, its black square size m) on a plain wall, straight ahead distance m from the
    camera and turned slant degrees about the upright; drawn fine times finer, then shrunk as a sensor would."""
    cell = 40
    tag = np.full((12 * cell, 12 * cell), 230, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag[2 * cell:10 * cell, 2 * cell:10 * cell] = cv2.aruco.generateImageMarker(dictionary, 3, 8 * cell)
    half, s = size * 12 / 8 / 2, math.radians(slant)
    f = fine * width / 2 / math.tan(math.radians(fov) / 2)
    points = [(u * math.cos(s), -v, distance + u * math.sin(s)) for u, v in ((-half, half), (half, half),
                                                                               (half, -half), (-half, -half))]
    drawn = np.float32([(fine * width / 2 + f * x / z, fine * height / 2 + f * y / z) for x, y, z in points])
    corners = np.float32([(0, 0), (12 * cell, 0), (12 * cell, 12 * cell), (0, 12 * cell)])
    big = cv2.warpPerspective(tag, cv2.getPerspectiveTransform(corners, drawn), (fine * width, fine * height),
                              borderValue=230)
    return cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)


def test_reads_the_tags_distance_and_slant():
    _, detect = tag_camera.detector()
    distance, slant, bearing, _ = tag_reach.read(frame(1.5, 0), detect)
    assert abs(distance - 1.5) < 0.08 and slant < 12 and abs(bearing) < 2
    distance, slant, _, _ = tag_reach.read(frame(1.5, 50), detect)
    assert abs(distance - 1.5) < 0.1 and abs(slant - 50) < 12
    assert tag_reach.truth("tag-2-at-60-dim") == (2 + SONAR_X - CAMERA_X, 60.0)


def test_reads_a_sessions_films(tmp_path, capsys):
    def save(name, frames, ahead=0):
        jpegs = [np.frombuffer(cv2.imencode(".jpg", f)[1].tobytes(), np.uint8) for f in frames]
        meta = {"ahead": ahead, "start": 100.0, "log": [[0.5, 0, 0, 0, 1.4], [1.5, 0, 0, 0, 0.9]]}
        np.savez(tmp_path / f"{name}.npz", meta=json.dumps(meta), times=100.0 + np.arange(len(jpegs)) * 0.5,
                 frames=np.array(jpegs, dtype=object))

    save("tag-1-at-0", [frame(1.015, 0)] * 3)
    save("tag-12-at-75", [frame(12, 75)] * 3)
    save("walk-to-tag", [frame(1.5, 0), frame(1.4, 0), frame(1.0, 0), frame(0.9, 0)], ahead=1)
    tag_reach.main(str(tmp_path))
    out = capsys.readouterr().out
    assert "   0°  1.00 (1.00)            -\n  75°            -  0.00 (0.00)\n" in out
    assert "scale 1: 0° 1 m, 75° none" in out and "0-1 s     2  1.00  1.00   1.47" in out


def test_the_printed_page_reads_as_its_tag_at_its_size():
    """robot/print_tag.py's page with its rectangles filled at 2 px a mm: the detector reads the tag's id (a page drawn
    upside down reads none), the black square is 160 mm across, its centre 110 mm above the page's bottom edge, and
    the cross-reference table points at each object."""
    data, k = print_tag.pdf(5, 160), 2
    page = np.full((297 * k, 210 * k), 255, np.uint8)
    for line in data.split(b"stream\n")[1].split(b"endstream")[0].decode().splitlines():
        if line.endswith(" re"):
            x, y, w, h = (float(v) / print_tag.PT * k for v in line.split()[:4])
            page[round(297 * k - y - h):round(297 * k - y), round(x):round(x + w)] = 0
    _, detect = tag_camera.detector()
    assert [i for i, _ in detect(page)] == [5]
    rows, cols = np.where(page == 0)
    assert (cols.max() + 1 - cols.min()) / k == 160 and (rows.max() + 1 - rows.min()) / k == 160
    assert 297 - (rows.min() + rows.max() + 1) / 2 / k == 110
    table = data.split(b"xref\n")[1].split(b"trailer")[0].split(b"\n")[2:7]
    assert all(data[int(e[:10]):].startswith(b"%d 0 obj" % i) for i, e in enumerate(table, 1))
