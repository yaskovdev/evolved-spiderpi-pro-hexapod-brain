"""Exp451. Keep two placements possible when choosing a single path from one delivered history."""
import numpy as np

FITS = ("left", "right", "shuffle_left", "shuffle_right", "angles_left", "angles_right")
METHODS = ("bothsides", "average", "blend", "regret", "shuffle", "angles")


def pairs(keys):
    from robot import view_route_fixed, view_route_trial as trial

    starts = {(room, layout, seed): None for room, (_, layout, seed) in trial.starts(trial.SEEDS)}
    for i, (room, layout, seed) in enumerate(keys):
        key = room, layout, int(seed)
        if key not in starts or starts[key] is not None:
            raise ValueError("unexpected or duplicate departure")
        starts[key] = i
    for draw, room, stream, (left, right) in view_route_fixed.pairs(starts):
        if (left is None) != (right is None):
            raise ValueError(f"incomplete flank pair: {draw} {room} {stream}")
        if left is not None:
            yield draw, left, right


def samples(fold, training, keys):
    # Draw even for a seed with no departures. Its bit still fixes the sequence for later draws.
    rng = np.random.default_rng([451, fold])
    flip = {draw: rng.integers(2) for draw in sorted(training)}
    kept = [(left, right, flip[draw]) for draw, left, right in pairs(keys) if draw in flip]
    if not kept:
        raise ValueError("no training pairs")
    left, right, swap = np.asarray(kept).T
    return dict(left=left, right=right, shuffle_left=np.where(swap, right, left),
                shuffle_right=np.where(swap, left, right), angles_left=left, angles_right=right)


def columns(fit):
    from robot import body_query

    if fit not in FITS:
        raise ValueError(fit)
    return body_query.columns("blind" if fit.startswith("angles_") else "field")


def choose(values, lengths):
    from robot import body_query

    if (values.shape != (len(FITS), len(body_query.ROUTES), 25) or not ((0. <= values) & (values <= 1.)).all()
            or lengths.shape != (len(body_query.ROUTES),) or not np.isfinite(lengths).all()):
        raise ValueError("invalid paired forecasts")
    peaks = values.max(axis=2)
    sides = peaks[:2]
    regret = sides - sides.min(axis=1, keepdims=True)
    costs = (sides.max(axis=0), sides.mean(axis=0), values[:2].mean(axis=0).max(axis=1),
             regret.max(axis=0), peaks[2:4].max(axis=0), peaks[4:].max(axis=0))
    return {m: body_query.select(c[:, None], lengths, 0.) for m, c in zip(METHODS, costs, strict=True)}
