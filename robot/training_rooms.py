"""Exp450. Hold out whole draws, never select a predictor by the room being visited."""
import numpy as np

METHODS = ("mixed", "directions", "distant", "gateonly", "centreonly")
FITS = METHODS


def samples(fold, held, keys, distant):
    from robot import view_route_trial as trial

    rooms, _, draws = keys.T
    eligible = ~np.isin(draws.astype(int), held)
    if not np.isin(rooms, trial.ROOMS).all() or np.isin(distant[:, 2].astype(int), trial.SEEDS).any():
        raise ValueError("wrong room or overlapping training populations")
    rng = np.random.default_rng([450, fold])
    gate, centre = (rng.permutation(np.flatnonzero(eligible & (rooms == room))) for room in trial.ROOMS)
    n = min(len(gate), len(centre)) // 2 * 2
    if not n or n > len(distant):
        raise ValueError("not enough distinct training departures")
    mixed = np.r_[gate[:n // 2], centre[:n // 2]]
    return dict(mixed=mixed, directions=mixed, distant=rng.permutation(len(distant))[:n],
                gateonly=gate[:n], centreonly=centre[:n])


def columns(method):
    from robot import body_query

    if method not in METHODS:
        raise ValueError(method)
    return body_query.columns("blind" if method == "directions" else "field")


def choose(values, lengths):
    from robot import body_query

    if (values.shape != (len(METHODS), len(body_query.ROUTES), 25)
            or not ((0. <= values) & (values <= 1.)).all() or not np.isfinite(lengths).all()):
        raise ValueError("invalid point forecasts")
    return {m: body_query.select(p, lengths, 0.) for m, p in zip(METHODS, values, strict=True)}
