"""Exp342. Score the distribution of two real errors conditional on two usable readings."""
import argparse
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.stats import energy_distance

from robot import paired_views
from robot.mat_replay import write
from spider import forage2d, landing

MODELS = dict(fresh=0., share=.90, lock=.99)
PRIMARY = dict(step="0.1-inf", walk="0.1-inf", hold="19-0.5")
N = 10000


def geometry(poses, disc):
    yaw = np.radians(poses[:, 2])
    eyes = poses[:, :2] + forage2d.CAMERA_X * np.column_stack((np.cos(yaw), np.sin(yaw)))
    delta = disc - eyes
    bearing = (np.arctan2(delta[:, 1], delta[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
    return yaw, delta, bearing, np.linalg.norm(delta, axis=1)


def usable(bearing, distance):
    return ((abs(bearing) < forage2d.FIELD) & (distance * np.cos(bearing) >= forage2d.MAT_NEAR)
            & (distance < forage2d.REACH))


def errors(yaw, delta, bearing, distance):
    angle = bearing + yaw
    return 100 * (distance[..., None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1) - delta)


def metrics(error):
    a, b = error[..., 0, :], error[..., 1, :]
    gap = np.linalg.norm(a - b, axis=-1)
    miss = np.linalg.norm((a + b) / 2, axis=-1)
    return gap, miss, (gap <= 3) & (miss > 100 * landing.DISC)


def forecast(geometry, draws, fraction):
    yaw, delta, bearing, distance = geometry
    noise = np.sqrt(fraction) * draws[:, :1] + np.sqrt(1. - fraction) * draws[:, 1:]
    a = bearing + np.radians(4.) * noise[..., 0]
    d = distance * (1. + .08 * noise[..., 1])
    keep = usable(a, d).all(axis=1)
    if not keep.any():
        raise ValueError("no pair survived the measurement gate")
    return metrics(errors(yaw, delta, a[keep], d[keep]))


def score(row, pair, draws):
    poses, disc, reports = pair
    geo = geometry(poses, disc)
    yaw, delta, bearing, distance = geo
    a, d = reports.T
    if not usable(a, d).all():
        raise ValueError("ineligible recorded pair")
    e = errors(yaw, delta, a, d)
    gap, miss, wrong = metrics(e)
    data = dict(**row, visible=int(usable(bearing, distance).all()), gap=gap, miss=miss, wrong=int(wrong))
    for i in range(2):
        data.update({f"x{i}": e[i, 0], f"y{i}": e[i, 1], f"bearing{i}": np.degrees(a[i] - bearing[i]),
                     f"range{i}": d[i] / distance[i] - 1., f"true_deg{i}": np.degrees(bearing[i]),
                     f"true_m{i}": distance[i]})
    for name, fraction in MODELS.items():
        gaps, misses, outside = forecast(geo, draws, fraction)
        result = dict(**data, model=name, accepted=len(gaps), predicted=outside.mean())
        for key, value, simulated in (("gap", gap, gaps), ("miss", miss, misses)):
            # The squared energy distance to a point mass is twice the integral of squared CDF error.
            result[key + "_crps"] = .5 * energy_distance(simulated, [value]) ** 2
            low, middle, high = np.percentile(simulated, (5, 50, 95))
            result.update({key + "_low": low, key + "_median": middle, key + "_high": high,
                           key + "_covered": int(low <= value <= high)})
        yield result


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if not r["reason"]:
            groups[r["kind"], r["setting"], r["visible"]].append(r)
            if r["kind"] == "walk":
                groups[r["kind"], r["setting"], "both"].append(r)
    for (kind, setting, visible), group in groups.items():
        units = sorted({r["unit"] for r in group})
        samples = np.random.default_rng(342).integers(len(units), size=(N, len(units)))
        fresh = {}
        for model in MODELS:
            part = [r for r in group if r["model"] == model]
            by_unit = [[r for r in part if r["unit"] == u] for u in units]
            result = dict(kind=kind, setting=setting, visible=visible, model=model, pairs=len(part), units=len(units),
                          wrong=sum(r["wrong"] for r in part), covered=sum(r["miss_covered"] for r in part),
                          min_accepted=min(r["accepted"] for r in part))
            for k in ("gap", "miss", "gap_crps", "miss_crps", "gap_covered", "miss_covered", "predicted", "accepted"):
                values = np.array([np.mean([r[k] for r in batch]) for batch in by_unit])
                result[k] = values.mean()
                if k.endswith("_crps"):
                    delta = values - fresh.setdefault(k, values)
                    result[k + "_change"] = delta.mean()
                    result[k + "_lo"], result[k + "_hi"] = np.percentile(delta[samples].mean(axis=1), (2.5, 97.5))
            yield result


def main(root, out):
    rng = np.random.default_rng(342)
    inventory, scores = [], []
    for row, pair in chain(paired_views.walks(root), paired_views.holds(root)):
        inventory.append(row)
        if pair is not None:
            scores.extend(score(row, pair, rng.standard_normal((N, 3, 2))))
    summary = list(summarize(scores))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("inventory", inventory), ("scores", scores), ("summary", summary)):
        write(out / f"{name}.tsv", data)
    for r in summary:
        if r["setting"] == PRIMARY[r["kind"]]:
            print(*(r[k] for k in ("kind", "visible", "model", "pairs", "units", "covered", "wrong")),
                  *(round(r[k], 3) for k in ("gap_crps", "miss_crps", "miss_covered", "predicted", "accepted")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs directory with exp297, 316, 317, 327 and 333")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
