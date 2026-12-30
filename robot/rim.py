"""Exp281: a short-range vector from the visible rim of the plain green disc, never a map update."""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from robot import mat_detector as eye
from robot.lie_check import HEIGHT, green_mask
from spider.landing import DISC

# Closed jaws on the disc-free sweep_550_91_450.jpg, doubled to 640 x 480 and padded outwards.
OUTLINE = np.int32([(214, 479), (255, 445), (260, 399), (278, 379), (374, 379), (391, 399),
                    (397, 441), (442, 479)])


def circle(points, *, parts=()):
    """Fit in metres on the floor. The image ellipse's centre need not project to the disc's centre."""
    if len(points) < 24:
        return None
    a = np.column_stack((2 * points, np.ones(len(points))))
    initial, _, rank, _ = np.linalg.lstsq(a, np.sum(points**2, axis=1), rcond=None)
    if rank < 3:
        return None

    def residual(centre):
        return np.linalg.norm(points - centre, axis=1) - DISC

    result = least_squares(residual, initial[:2], loss="soft_l1", f_scale=0.008)
    inliers = np.abs(result.fun) <= 0.015
    if not result.success or inliers.mean() < 0.7 or not 0.1 <= result.x[0] <= 1.:
        return None
    if parts and not all(group.any() for group in np.split(inliers, np.cumsum(parts)[:-1])):
        return None
    x, y = (points[inliers] - result.x).T
    sectors = np.floor(np.arctan2(y, x) * 12 / math.pi).astype(int) % 24
    if len(np.unique(sectors)) < 6:
        return None
    return result.x


def pieces(frame, pitch, outline=False):
    contours, _ = cv2.findContours(green_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    row, left, right = eye.CLAWS
    if outline:
        hidden = cv2.fillPoly(np.zeros(frame.shape[:2], np.uint8), [OUTLINE], 1)
        hidden = cv2.dilate(hidden, np.ones((7, 7), np.uint8))
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 300 or min(cv2.boundingRect(contour)[2:]) < 12:
            continue
        u, v = contour[:, 0].T
        keep = (u >= 3) & (u < 637) & (v >= 3) & (v < 477)
        if outline:
            keep &= hidden[v, u] == 0
        else:
            keep &= (v < row - 3) | (u < left - 3) | (u >= right + 3)
        points = np.column_stack(eye.image_to_ground(u[keep], v[keep], HEIGHT, math.radians(pitch)))
        points = points[(points[:, 0] > 0) & (points[:, 0] < 1.2)]
        if len(points):
            yield points


def detect(frame, pitch):
    """Centre (forward, left) from the camera, or no usable arc. Pitch in degrees."""
    for points in pieces(frame, pitch):
        centre = circle(points)
        if centre is not None:
            return centre
    return None


def sensitivity(frame, pitch):
    """Exp282: change only the exclusion, then also let arcs on opposite sides of the jaws cooperate."""
    parts = list(pieces(frame, pitch, outline=True))
    for points in parts:
        centre = circle(points)
        if centre is not None:
            return {"outline": centre, "pooled": centre}
    pooled = circle(np.concatenate(parts), parts=list(map(len, parts))) if len(parts) > 1 else None
    return {"outline": None, "pooled": pooled}
