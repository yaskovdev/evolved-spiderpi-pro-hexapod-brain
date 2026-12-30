"""Exp301: look for dark or relatively near uprights. No labels or motion in this measurement."""
import cv2
import numpy as np

from robot import approach_risk as risk, mat_detector, rim
from robot.floor_replay import live_brain
from spider import forage2d

CUT = {"grey": 30., "depth": .08}
WIDTHS = np.arange(12, 53, 8)
BOTTOMS = np.arange(192, 465, 4)
COLUMNS = np.arange(2, 640, 4)


def cells(image):
    return image.reshape(120, 4, 160, 4)


def claw():
    mask = cv2.fillPoly(np.zeros((480, 640), np.uint8), [rim.OUTLINE], 1)
    return cells(cv2.dilate(mask, np.ones((7, 7), np.uint8))).any(axis=(1, 3))


HIDDEN = claw()


def grey(frame):
    return cells(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)).mean(axis=(1, 3))


def band(field, width, view):
    """Contrast in a 16 px band starting at each grid row. NaN if any of the three boxes is incomplete."""
    size = (width // 4, 4)
    total = cv2.boxFilter(field, cv2.CV_64F, size, anchor=(-1, 0), normalize=False, borderType=cv2.BORDER_CONSTANT)
    count = cv2.boxFilter((~HIDDEN).astype(np.uint8), cv2.CV_32S, size, anchor=(-1, 0),
                          normalize=False, borderType=cv2.BORDER_CONSTANT)
    area = size[0] * size[1]
    total[count < area] = np.nan
    d = size[0] + 1
    centre = total[:, d:-d]
    sides = np.minimum(total[:, :-2 * d], total[:, 2 * d:])
    score = np.full_like(total, np.nan)
    if view == "grey":
        score[:, d:-d] = (sides - centre) / area
    else:
        score[:, d:-d] = 1. - centre / sides
    return score


def scan(field, view):
    scores, below = [], []
    end = BOTTOMS // 4
    for width in WIDTHS:
        b = band(field, int(width), view)
        scores.append(np.minimum(np.minimum(b[end - 12], b[end - 8]), b[end - 4]))
        below.append(b[end])
    scores = np.stack(scores)
    feet = (scores >= CUT[view]) & (np.stack(below) < CUT[view] / 2)
    return scores, feet


def coordinates(mask):
    w, i, j = np.nonzero(mask)
    return COLUMNS[j], BOTTOMS[i], WIDTHS[w]


def project(u, v, pitch):
    x, y = mat_detector.image_to_ground(u, v, live_brain.CAMERA_HEIGHT, pitch)
    sector = np.rint((np.arctan2(y, x) + forage2d.FIELD) / (2 * risk.HALF)).astype(int)
    return np.hypot(x, y), sector.clip(0, forage2d.WALL_RAYS - 1)


def nearest(u, v, widths, pitch):
    distance, sector = project(u, v, pitch)
    for j in np.unique(sector):
        i = np.argmin(np.where(sector == j, distance, np.inf))
        yield dict(ray=j, u=u[i], v=v[i], width=widths[i], distance=distance[i])
