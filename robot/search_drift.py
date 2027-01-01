"""Exp446. Estimate drift from a running gait, not the displacement requested for a search step."""
import numpy as np

TERMS = dict(clock=[0], rate=[0, 1, 2], order=[0, 3, 4], plus=[0, 1, 2, 3, 4])
METHODS = ("field", "yaw", *TERMS, "refit")


def basis(history):
    from robot import echo_clock

    reports, _, commands = history
    n = len(reports) - 1
    if n <= 0 or commands.shape != (n * echo_clock.EVERY, 3):
        raise ValueError("commands must end at the last poll")
    dt = echo_clock.EVERY / echo_clock.HZ
    yaw = reports[:, 2]
    rate = np.diff(yaw) / dt
    turn = commands[:, 0].reshape(n, echo_clock.EVERY).mean(axis=1)
    terms = np.column_stack((np.ones(n), rate.clip(min=0.), (-rate).clip(min=0.),
                             turn.clip(min=0.), (-turn).clip(min=0.)))
    # Complex multiplication rotates the unknown forward + i*lateral velocity into start axes.
    heading = np.exp(.5j * (yaw[:-1] + yaw[1:]))
    return terms * (dt * heading[:, None])


def fit(design, targets):
    weights = {}
    for method, indices in TERMS.items():
        w, _, rank, _ = np.linalg.lstsq(design[:, indices], targets, rcond=None)
        if rank != len(indices) or not np.isfinite(w).all():
            raise ValueError(f"unidentified drift: {method}")
        weights[method] = w
    return weights


def calibration(root):
    from robot import guard_report, post_pair_report, rank_fit, region_report

    with np.load(root / "exp416/labels.npz") as z:
        keys = [(c, layout, int(s)) for c, layout, s in z["keys"]]
        endpoints = z["q"][:, :2]
    seeds = np.unique([k[2] for k in keys])
    rank_fit.check_seeds(seeds)
    if len(set(keys)) != len(keys) or len(keys) != 2290 or len(seeds) != 578:
        raise ValueError("expected the exp416 training starts")
    examples = {}
    needed = set(keys)
    for name in ("exp390", "exp403", "exp404"):
        folder = root / name / "train"
        initial = {region_report.key(r): float(r["heading"]) for r in guard_report.read(folder / "returns.tsv")
                   if r["arm"] == "still"}
        for key, history in post_pair_report.load(folder / "histories.npz").items():
            if key not in needed:
                continue
            if key in examples or history[2][:, 1:].any() or history[0][:, :2].any() or history[0][0, 2]:
                raise ValueError("expected unique turn-only training searches")
            examples[key] = basis(history).sum(axis=0), initial[key]
    design, angles = zip(*(examples[k] for k in keys), strict=True)
    targets = (endpoints[:, 0] + 1j * endpoints[:, 1]) * np.exp(-1j * np.asarray(angles))
    return fit(np.asarray(design), targets)


def register(history, method, weights):
    reports, views, commands = history
    xy = reports.copy()
    drift = np.cumsum(basis(history)[:, TERMS[method]] @ weights[method])
    xy[1:, 0] += drift.real
    xy[1:, 1] += drift.imag
    return xy, views, commands
