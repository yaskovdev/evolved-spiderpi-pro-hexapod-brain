from itertools import groupby, product

import numpy as np

from robot import echo_runs


def test_exact_generation_matches_all_sequences_and_counts_a_long_run_once():
    p = np.array([[.09, .85, .27], [.42, .96, .65]])
    cells = [0, 1, 0, 0, 1, 1, 0]
    mass = np.zeros(len(cells) + 1)
    totals = np.zeros(3)
    for bits in product((0, 1), repeat=len(cells)):
        weight, previous = 1., 2
        for cell, bit in zip(cells, bits):
            chance = p[cell, previous]
            weight *= chance if bit else 1. - chance
            previous = bit
        mass[sum(bits)] += weight
        onsets = sum(a < b for a, b in zip(bits, bits[1:]))
        triples = sum(len(list(run)) >= 3 for value, run in groupby(bits) if value)
        totals += weight * np.array([sum(bits), onsets, triples])
    np.testing.assert_allclose(echo_runs.distribution(cells, p), mass)
    np.testing.assert_allclose(np.sum(list(echo_runs.generate(cells, p)), axis=0), totals)


def test_missing_pose_and_new_walk_reset_both_training_and_prediction():
    walks = [[(1, 1), (0, 0), (-1, 0), (1, 1)], [(1, 0), (1, 1)]]
    counts = echo_runs.fit(walks)
    assert counts[:, :2].sum() == 2
    assert counts[0, 1, 0] == counts[1, 0, 1] == 1
    p = echo_runs.probabilities(counts, "both")
    stats, forecasts = echo_runs.score(walks[0], p)
    assert (stats["adjacent"], stats["onset"]) == (1, 0)
    assert forecasts[2] == (None, None)
    assert forecasts[0] == forecasts[3] == (4 / 6, 4 / 6)


def test_flipping_a_recorded_bit_affects_only_the_next_conditional_prediction():
    p = np.array([[.07, .9, .25]])
    _, before = echo_runs.score([(0, 0), (0, 0), (0, 1)], p)
    _, after = echo_runs.score([(0, 1), (0, 0), (0, 1)], p)
    assert before[1][0] == .07 and after[1][0] == .9
    assert before[0] == after[0] and before[2] == after[2]
    assert before[1][1] == after[1][1]
