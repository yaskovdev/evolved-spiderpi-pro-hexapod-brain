"""Exp452. Forecast a closed-loop approach from the unbraked commands we can propose now."""
import numpy as np

SECONDS = 12
BLOCK = SECONDS * 3
METHODS = ("static", "past", "proposed", "travel", "preview", "remember")


def recent(history):
    from robot import path_correction, return_body, return_scan

    reports, views, actions = history
    n = len(views)
    if (not n or actions.shape != (n * return_body.HZ, 3) or reports.shape != (n * return_scan.RATE + 1, 4)
            or not np.array_equal(views[:, 0], np.arange(1, n + 1) * return_body.HZ)):
        raise ValueError("past commands must end at the departure reading")
    positions = reports[::return_scan.RATE, :3]
    delta = np.diff(positions, axis=0)
    delta[:, :2] = delta[:, :2] @ path_correction.axes(positions[-1, 2])
    steps = min(n, SECONDS)
    state = np.zeros((SECONDS, 4))
    state[-steps:, :3] = delta[-steps:]
    state[-steps:, 3] = 1.
    orders = np.zeros((SECONDS, 3))
    orders[-steps:] = actions.reshape(n, return_body.HZ, 3)[-steps:].mean(axis=1)
    return state.ravel(), orders.ravel()


def preview(target, first, second):
    from robot import envelope_route

    orders = []
    poses = envelope_route.pursuit(target, 0, first, second_fraction=second / first if first else 0.,
                                   seconds=SECONDS, leg=0 if first else 2, orders=orders)
    requests = np.zeros((SECONDS, 3))
    if orders:
        requests[:len(orders)] = orders
    # A stopped forecast stays where the pursuit ended, not back at the origin.
    travel = poses[np.minimum(np.arange(1, SECONDS + 1) * 10, len(poses) - 1)]
    return requests.ravel(), travel.ravel()


def features(history):
    from robot import body_query, early_routes, path_correction, rank_routes

    state, past = recent(history)
    scan = rank_routes.replay(history, sides=True)
    target = path_correction.axes(scan.axis[0] - history[0][-1, 2])[:, 0] * scan.distance[0]
    requests, travel = zip(*(preview(target, *offsets) for offsets in early_routes.PATHS.values()), strict=True)
    _, lengths = body_query.queries(scan.distance[0])
    shared = np.broadcast_to(np.r_[state, past], (len(lengths), len(state) + len(past)))
    x = np.column_stack((scan.inputs[1:], shared, requests, travel))
    if not np.isfinite(x).all():
        raise ValueError("non-finite command forecast")
    return x, lengths


def design(features, method):
    if method not in METHODS:
        raise ValueError(method)
    x = features.copy()
    if method not in ("past", "remember"):
        x[..., -3 * BLOCK:-2 * BLOCK] = 0.
    if method not in ("proposed", "preview", "remember"):
        x[..., -2 * BLOCK:-BLOCK] = 0.
    if method not in ("travel", "preview", "remember"):
        x[..., -BLOCK:] = 0.
    return x


def choose(scores, lengths):
    from robot import body_query, rank_routes

    if (scores.shape != (len(METHODS), len(body_query.ROUTES), len(rank_routes.TARGETS))
            or not ((0. <= scores) & (scores <= 1.)).all() or lengths.shape != scores.shape[1:2]
            or not np.isfinite(lengths).all()):
        raise ValueError("invalid walk probabilities or lengths")
    clean = scores[..., rank_routes.TARGETS.index("clean")]
    return {m: body_query.select(-p[:, None], lengths, 0.) for m, p in zip(METHODS, clean, strict=True)}
