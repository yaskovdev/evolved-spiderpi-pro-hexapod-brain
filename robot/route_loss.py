"""Exp423. What would replacing the unmodified approach lose in the same situation?"""
import numpy as np

from robot import clutter_fit, lane_fit, practice_fit, practice_trial

RULES = ("protect", "apart", "keep", "seconds", "average", "uniform")
FORECASTS = ("protect", "apart", "uniform")
TARGETS = ("clear", "hit", "clean", "any_load", "negative_contact_s")


def outcomes(paths):
    values = np.array([[1 - int(p["touch"]), int(p["hit"]), int(p["clean"]), int(p["any_load"]),
                        -float(p["contact_s"])] for p in paths])
    clear, hit, clean, load, seconds = values.T
    if (not np.isfinite(values).all() or not np.isin(values[:, :4], (0, 1)).all()
            or np.any(clean != clear * hit) or np.any(hit > load) or np.any(seconds > 0)
            or np.any((seconds == 0) != clear)):
        raise ValueError("inconsistent motion outcomes")
    return values


def training_sources(root):
    source = root / "exp420"
    keys = practice_trial.schedule(root, source)
    shade = clutter_fit.load(source / "shade", False, schedule=lambda: keys, draw=practice_trial.draw)
    return dict(old=lane_fit.rooms(root, root / "exp404/train", False), shade=shade,
                step=practice_fit.steps(source, keys, shade[0]))


def training(root):
    from robot import rank_routes, region_report

    source = root / "exp420"
    sources = training_sources(root)
    with np.load(source / "training.npz") as data:
        slots = data["practice"]
        menus = {tuple(k): i for i, k in enumerate(data["keys"])}
        inputs, labels, paired = (data[k] for k in ("inputs", "labels", "paired"))
        order = data["keys"][slots]
    found = {}
    for name, (groups, scans) in sources.items():
        x, targets, rows = lane_fit.examples(groups, scans, "loose")
        for i, r in enumerate(rows):
            key = region_report.key(r)
            j = menus[name, *map(str, key)]
            if j in found or r["paired"] != paired[j]:
                raise ValueError("repeated or mismatched training placement")
            np.testing.assert_array_equal(x[i], inputs[j])
            np.testing.assert_array_equal(targets["loosepair"][i], labels[j])
            table = outcomes([groups[key][a] for a in rank_routes.MENU])
            np.testing.assert_array_equal(table[:, :4], targets["loose"][i])
            found[j] = table
    return order, np.stack([found[j] for j in slots])


def losses(values):
    return np.maximum(values[..., :1, :] - values, 0.)


class Situations:
    def __init__(self, tables):
        self.tables = tables
        self.paired = losses(tables)
        self.absent = (1 - tables[:, 1:, :4]).reshape(len(tables), -1)
        self.uniform = tables.mean(axis=0), self.paired.mean(axis=0)
        self.seconds = -tables[:, :, -1]
        self.order = self.seconds[:, 0].argsort(kind="stable")
        self.default = self.seconds[self.order, 0]
        self.count = self.default.searchsorted(self.seconds)

    def independent(self, weights, means):
        result = np.zeros_like(means)
        result[1:, :4] = means[0, :4] * (weights @ self.absent).reshape(-1, 4)
        # For a detour lasting t, only defaults shorter than t contribute t - default.
        w = weights[self.order]
        mass = np.r_[0., w.cumsum()]
        total = np.r_[0., (w * self.default).cumsum()]
        n = self.count[:, 1:]
        result[1:, -1] = weights @ (self.seconds[:, 1:] * mass[n] - total[n])
        return result

    def forecast(self, weights):
        if (weights.shape != (len(self.tables),) or not np.isclose(weights.sum(), 1., rtol=0., atol=1e-12)
                or np.any(weights < 0)):
            raise ValueError("expected a distribution over training slots")
        means, paired = ((weights @ t.reshape(len(weights), -1)).reshape(t.shape[1:])
                         for t in (self.tables, self.paired))
        return np.stack((means, paired, self.independent(weights, means)))


def select(means, loss=None, *, time=True):
    from robot import rank_routes

    change = means - means[0]
    if loss is not None:
        change -= loss
    if not np.isfinite(change).all() or np.any(change[0]):
        raise ValueError("invalid comparison to the original route")
    eligible = rank_routes.checks(change[:, :4]).all(axis=1)
    if time:
        eligible &= change[:, -1] >= 0.
    return rank_routes.MENU[np.where(eligible, change[:, 2], 0.).argmax()]


def choices(forecast, uniform):
    from robot import rank_routes

    means, paired, apart = forecast
    average = select(means, time=False)
    if average != rank_routes.select(means[:, :4]):
        raise ValueError("different unpenalised selector")
    return dict(protect=select(means, paired), apart=select(means, apart), keep=select(means, paired, time=False),
                seconds=select(means), average=average, uniform=select(*uniform))
