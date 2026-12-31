"""Exp424. At departure, warn of first contact on the original route."""
import numpy as np
from scipy.special import expit
import torch

from robot import rank_fit, route_loss

WARNINGS = ("alarm", "plan", "clock")
RULES = (*WARNINGS, "offer", "plain")
DEFAULT = "spinhold"


def lead_time(row, seconds):
    first = row["first_s"]
    if (first != "") != bool(int(row["touch"])):
        raise ValueError("inconsistent time of first contact")
    return float(first) - seconds if first != "" else np.inf


def training(root):
    from robot import early_trial, return_body

    with np.load(root / "exp420/training.npz") as z:
        slots = z["practice"]
        keys = z["keys"][slots]
        x = z["inputs"][slots, 0, :-1]
    with np.load(root / "exp423/training.npz") as z:
        np.testing.assert_array_equal(z["keys"], keys)
        contact = 1 - z["tables"][:, 0, 0]
    unique = {}
    for i, key in enumerate(keys):
        j = unique.setdefault(tuple(key), i)
        if i != j:
            np.testing.assert_array_equal(x[i], x[j])
            if contact[i] != contact[j]:
                raise ValueError("inconsistent repeated placement")
    if len(unique) != 1920:
        raise ValueError("changed training population")
    sources = route_loss.training_sources(root)
    lead = []
    for (source, condition, layout, seed), i in unique.items():
        groups, histories = sources[source]
        k = condition, layout, int(seed)
        row = groups[k][DEFAULT]
        seconds = len(histories[k][2]) / return_body.HZ
        if seconds != early_trial.SECONDS - x[i, 0] or int(row["touch"]) != contact[i]:
            raise ValueError("changed training clock or event")
        lead.append(lead_time(row, seconds))
    rows = list(unique.values())
    seeds = keys[rows, -1].astype(int)
    draws = np.unique(seeds)
    rank_fit.check_seeds(draws)
    if len(draws) != 567:
        raise ValueError("wrong number of draws")
    reserved = np.random.default_rng(424).permutation(draws)[:114]
    return dict(keys=keys[rows], inputs=x[rows], lead=np.array(lead), reserved=np.isin(seeds, reserved))


def predict(data, features):
    x = (features - data["mean"]) / data["scale"]
    scores = []
    for name, width in zip(WARNINGS, data["widths"], strict=True):
        weights = ([data[f"{name}_{seed}_{i}"] for i in range(6)] for seed in rank_fit.SEEDS)
        scores.append(np.mean([expit(rank_fit.forward(x[:width], w)[0]) for w in weights]))
    return np.array(scores)


def train(examples):
    from robot import rank_routes

    x, lead, reserved = (examples[k] for k in ("inputs", "lead", "reserved"))
    fit = ~reserved & (lead >= 0.)
    clear = reserved & np.isposinf(lead)
    y = np.isfinite(lead[fit]).astype(float)
    data = dict(mean=x[fit].mean(axis=0), scale=np.maximum(x[fit].std(axis=0), .05), rate=y.mean(),
                widths=np.array([x.shape[1], rank_routes.PLAN, 1]))
    design = (x[fit] - data["mean"]) / data["scale"]
    torch.set_num_threads(1)
    for name, width in zip(WARNINGS, data["widths"], strict=True):
        for seed in rank_fit.SEEDS:
            weights = rank_fit.fit(design[:, :width], y[:, None], seed, point=True)
            data.update({f"{name}_{seed}_{i}": v for i, v in enumerate(weights)})
    data["scores"] = np.stack([predict(data, row) for row in x])
    data["cuts"] = np.quantile(data["scores"][clear], .8, axis=0, method="higher")
    print(fit.sum(), "fit,", clear.sum(), "clear calibration,", data["cuts"], flush=True)
    return data


def decide(scores, cuts, protect, average):
    offer = protect if protect != DEFAULT else average
    if (offer != DEFAULT) != (average != DEFAULT):
        raise ValueError("Protect was not a subset of Average")
    decision = dict(offer=offer)
    for name, risk, cut in zip(WARNINGS, scores, cuts, strict=True):
        decision[f"risk_{name}"] = risk
        decision[f"warn_{name}"] = int(risk > cut)
        decision[name] = offer if risk > cut else DEFAULT
    decision["plain"] = average if decision["warn_alarm"] else DEFAULT
    return decision
