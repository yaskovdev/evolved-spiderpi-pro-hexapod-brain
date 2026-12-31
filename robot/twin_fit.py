"""Exp399. Distil Side features at Cross departures, then fit only the output head on Cross."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from robot import clutter_fit, clutter_trial, leg_trial, rank_fit

STUDENTS = ("same", "twin")
METHODS = (*clutter_trial.FITS, *STUDENTS)


def matched(side, cross, bursts):
    """A seed is not enough: the two views must belong to the same executed prefix."""
    if side is None:
        return False
    a, b, c = side
    x, y, z = cross
    for before, after in ((a, x), (c, z), (b[:, :4], y[:, :4]), (b[:, 11:], y[:, 11:])):
        if not np.array_equal(before, after, equal_nan=True):
            return False
    np.testing.assert_array_equal(np.minimum(b[:, 4:11], bursts[:len(b)]), y[:, 4:11])
    return True


def counterparts():
    pairs = {}
    for side, cross in zip(clutter_trial.keys("side"), clutter_trial.keys("cross"), strict=True):
        if side[::2] != cross[::2] or cross in pairs:
            raise ValueError("different or repeated training draw")
        a, b = (clutter_trial.draw(seed, layout) for _, layout, seed in (side, cross))
        if a[:2] != b[:2] or not np.array_equal(a[2], b[2]) or a[3] != b[3]:
            raise ValueError("different start, posts or visibility")
        pairs[cross] = side
    return pairs


def examples(root):
    from robot import rank_routes

    groups, histories = clutter_fit.load(root / "exp360/train", True)
    extra, scans = clutter_fit.load(root / "exp390/train", False)
    groups.update(extra)
    histories.update(scans)
    selected, students = clutter_fit.select("cross", groups, histories)
    x, y, seeds = rank_fit.examples(selected, students)
    pairs = counterparts()
    targets, audit = [], []
    for key, inputs, seed in zip(students, x, seeds, strict=True):
        side = pairs[key]
        noisy = clutter_trial.noisy(key[1])
        if key[-1] != seed or noisy != (side != key):
            raise ValueError("misaligned student examples")
        clean, seen = histories.get(side), students[key]
        paired = not noisy or matched(clean, seen, clutter_trial.interference(int(seed)))
        target = inputs
        if paired:
            scan = rank_routes.replay(clean)
            ref = groups[side]["spinhold"]
            if scan.goal != int(ref["goal"]) or scan.original != float(ref["bend"]):
                raise ValueError("different teacher proposal")
            if ref["goal"] != selected[key]["spinhold"]["goal"]:
                raise ValueError("changed destination")
            if not noisy:
                np.testing.assert_array_equal(inputs, scan.inputs)
            target = scan.inputs
        targets.append(target)
        audit.append(dict(seed=int(seed), side=side[1], cross=key[1], noisy=int(noisy), paired=int(paired),
                          changed=int(not np.array_equal(inputs, target)),
                          different_bend=int(inputs[0, 5] != target[0, 5])))
    with np.load(root / "exp390/cross.npz") as z:
        np.testing.assert_array_equal(z["seeds"], seeds)
        np.testing.assert_array_equal(z["mean"], x.mean(axis=(0, 1)))
        np.testing.assert_array_equal(z["scale"], np.maximum(x.std(axis=(0, 1)), .05))
    return x, y, np.stack(targets), seeds, audit


def network(width, outputs):
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, outputs))


def hidden(model, x):
    # SpinHold is a proposal, not a fixed displacement common to the two reports.
    first = model[1](model[0](x[:, 1:]))
    return first, model[3](model[2](first))


def fit(x, y, reference, weights, seed, *, epochs=40, tune=10):
    teacher = network(x.shape[-1], y.shape[-1]).requires_grad_(False)
    for param, value in zip(teacher.parameters(), weights, strict=True):
        param.copy_(torch.as_tensor(value))
    first, second = hidden(teacher, torch.as_tensor(reference, dtype=torch.float32))

    torch.manual_seed(seed)
    student = network(x.shape[-1], y.shape[-1])
    features, outcomes = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y))
    encoder, head = student[:4], student[4]
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=.001)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            a, b = hidden(student, features[batch])
            loss = F.mse_loss(b, second[batch]) + .5 * F.mse_loss(a, first[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    encoder.requires_grad_(False)
    representation = encoder(features)
    head.load_state_dict(teacher[4].state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    for _ in range(tune):
        for batch in torch.randperm(len(x)).split(64):
            loss = rank_fit.paired_loss(head(representation[batch]), outcomes[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    params = [p.detach().numpy().astype(float) for p in student.parameters()]
    np.testing.assert_allclose(rank_fit.forward(x[:8], params), student(features[:8]).detach().numpy(),
                               atol=5e-5, rtol=1e-5)
    return params


def train(directory, out):
    leg_trial.controller(directory)
    from robot import rank_routes
    from robot.mat_replay import write

    torch.set_num_threads(1)
    root = directory.parent
    frozen = clutter_fit.predictors(root)
    teacher, base = frozen["side"], frozen["cross"]
    x, y, other, seeds, audit = examples(root)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "pairs.tsv", audit)
    print(len(x), "departures", sum(r["noisy"] for r in audit), "noisy",
          sum(r["paired"] * r["noisy"] for r in audit), "paired", flush=True)
    design = (x - base.mean) / base.scale
    for method, views in zip(STUDENTS, (x, other), strict=True):
        target = (views - teacher.mean) / teacher.scale
        data = dict(mean=base.mean, scale=base.scale, menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                    seeds=seeds, student=method)
        for seed, weights in zip(rank_fit.SEEDS, teacher.weights, strict=True):
            params = fit(design, y, target, weights, seed)
            data.update({f"rank_{seed}_{i}": v for i, v in enumerate(params)})
            print("fitted", method, seed, flush=True)
        np.savez_compressed(out / f"{method}.npz", **data)


def predictors(root, out):
    models = dict(clutter_fit.predictors(root))
    with np.load(root / "exp390/cross.npz") as ref:
        for method in STUDENTS:
            with np.load(out / f"{method}.npz") as z:
                if str(z["student"]) != method:
                    raise ValueError("wrong student")
                for k in ("seeds", "mean", "scale"):
                    np.testing.assert_array_equal(z[k], ref[k])
                models[method] = rank_fit.Predictor(z, "rank")
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360 and exp390")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.directory, args.out)
