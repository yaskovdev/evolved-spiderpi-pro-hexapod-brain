"""Exp430. Enumerate entire policies directly, without the fast solver's leaf or pair scores."""
from itertools import product

import numpy as np

from robot import paired_question as policy


def partitions(menus):
    x = menus.observed.reshape(-1, len(policy.QUESTIONS))
    draws = menus.draws.repeat(2)
    yield "", None, np.ones(len(x), dtype=bool)
    for name, column in zip(policy.QUESTIONS, x.T, strict=True):
        values = sorted(column[np.isfinite(column)])
        if not values:
            continue
        cuts = {values[(len(values) - 1) * i // 4] for i in range(4)}
        for cut in sorted(cuts):
            if len(set(draws[column <= cut])) >= 16 and len(set(draws[column > cut])) >= 16:
                yield name, float(cut), column <= cut


def enumerate_rules(search, menus):
    walks = menus.outcomes.reshape(-1, len(policy.ROUTES), 3)
    routes = range(len(policy.ROUTES))
    choices = np.array(list(product(routes, repeat=2)))
    for name, cut, answers in partitions(menus):
        actions = choices if name else choices[::len(routes)]
        index = np.where(answers[:, None], actions[:, 0], actions[:, 1])
        selected = walks[np.arange(len(walks))[:, None], index]
        pairs = (selected[::2, :, 0] & selected[1::2, :, 0]).sum(axis=0)
        clean, contacts, duration = selected.sum(axis=0).T
        paired = list(zip(pairs, -contacts, clean, -duration))
        single = list(zip(clean, -contacts, -duration))

        def winner(scores):
            k = max(range(len(scores)), key=scores.__getitem__)
            yes, no = actions[k]
            return scores[k], policy.Rule(search, name, cut, policy.ROUTES[yes], policy.ROUTES[no] if name else "")

        yield winner(paired), winner(single)


def verify(training, rules):
    winners = {}
    pair = rules["pair"]

    def accept(name, entry):
        if name not in winners or winners[name][0] < entry[0]:
            winners[name] = entry

    for search in policy.SEARCHES:
        if search not in training:
            continue
        for paired, single in enumerate_rules(search, training[search]):
            rule = paired[1]
            accept("pair", paired)
            accept("point", single)
            if not rule.question:
                accept("flat", paired)
            if search == pair.search:
                if not rule.question or rule.question in policy.CLOCK:
                    accept("clock", paired)
                if (rule.question, rule.cut) == (pair.question, pair.cut):
                    accept("same", single)
    if {k: r for k, (_, r) in winners.items()} != rules:
        raise ValueError("independent enumeration disagrees with frozen rules")
