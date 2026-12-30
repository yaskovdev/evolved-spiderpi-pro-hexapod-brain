"""Exp281: a short-range vector from the visible rim of the plain green disc, never a map update."""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from robot import mat_detector as eye
from robot.lie_check import HEIGHT, green_mask
from spider.landing import DISC


def circle(points):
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
    x, y = (points[inliers] - result.x).T
    sectors = np.floor(np.arctan2(y, x) * 12 / math.pi).astype(int) % 24
    if len(np.unique(sectors)) < 6:
        return None
    return result.x


def detect(frame, pitch):
    """Centre (forward, left) from the camera, or no usable arc. Pitch in degrees."""
    contours, _ = cv2.findContours(green_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    row, left, right = eye.CLAWS
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 300 or min(cv2.boundingRect(contour)[2:]) < 12:
            continue
        u, v = contour[:, 0].T
        keep = (u >= 3) & (u < 637) & (v >= 3) & (v < 477)
        keep &= (v < row - 3) | (u < left - 3) | (u >= right + 3)
        points = np.column_stack(eye.image_to_ground(u[keep], v[keep], HEIGHT, math.radians(pitch)))
        centre = circle(points[(points[:, 0] > 0) & (points[:, 0] < 1.2)])
        if centre is not None:
            return centre
    return None
