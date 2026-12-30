"""A green disc on the floor and the projection of the body box in model.py. Metres, x ahead, y left."""
import numpy as np

BELLY = np.array([0.114, 0.075])
DISC = 0.125


def overlap(vector):
    """Signed reach of the rim past the closest point on the belly. Not an electrical contact."""
    return DISC - np.linalg.norm(np.maximum(np.abs(vector) - BELLY, 0.), axis=-1)
