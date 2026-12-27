import math

import cv2
import numpy as np

import json

from robot import mat_eval
from robot.mat_detector import MAT, ground_to_image, detect

H, PITCH = 0.39, 16.9


def floor_frame(seed=0):
    rng = np.random.default_rng(seed)
    frame = np.empty((480, 640, 3), np.uint8)
    frame[:] = (120, 150, 190)
    return np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)


def mat_frame(colour, x=1.5, y=0.3, seed=0):
    frame = floor_frame(seed)
    corners = [ground_to_image(x + a, y + b, H, math.radians(PITCH))
               for a, b in ((-MAT / 2, -MAT / 2), (-MAT / 2, MAT / 2), (MAT / 2, MAT / 2), (MAT / 2, -MAT / 2))]
    cv2.fillPoly(frame, [np.int32(corners)], colour)
    return frame


def test_finds_a_mat_drawn_where_it_would_lie():
    x, y = 1.5, 0.3
    found = detect(mat_frame((70, 70, 70), x, y), H, PITCH, green=None)
    assert found is not None
    bearing, distance, _ = found
    assert abs(distance - math.hypot(x, y)) < 0.1 * math.hypot(x, y)
    assert abs(math.degrees(bearing - math.atan2(y, x))) < 3


def test_plain_floor_has_no_mat():
    assert detect(floor_frame(1), H, PITCH) is None


def test_a_green_mat_is_found_and_a_grey_or_white_one_is_not():
    # The disc's colour on the parquet in the disc session's frames (BGR), the foil's grey and a sheet of paper.
    found = detect(mat_frame((60, 150, 110)), H, PITCH)
    assert found is not None and abs(found[1] - math.hypot(1.5, 0.3)) < 0.15
    assert detect(mat_frame((70, 70, 70)), H, PITCH) is None
    assert detect(mat_frame((235, 235, 235)), H, PITCH) is None


def test_mat_eval_counts_true_false_and_missed_mats(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), mat_frame((60, 150, 110)))
    cv2.imwrite(str(tmp_path / "b.jpg"), floor_frame(1))
    cv2.imwrite(str(tmp_path / "c.jpg"), mat_frame((60, 150, 110), seed=2))
    labels = {"a.jpg": [math.hypot(1.5, 0.3), math.degrees(math.atan2(0.3, 1.5))], "b.jpg": None, "c.jpg": None}
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    counts = mat_eval.evaluate(mat_eval.frames([str(tmp_path)]), labels, out=open(tmp_path / "out.txt", "w"))
    assert counts["frames"] == 3 and counts["found"] == 2
    assert (counts["true"], counts["false"], counts["miss"], counts["empty"]) == (1, 1, 0, 2)
