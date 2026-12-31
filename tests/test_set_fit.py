import math

import pytest
import torch

from robot import set_fit


@pytest.mark.parametrize("uniform", [False, True])
def test_two_winners_share_the_target_uniformly_or_in_proportion_to_the_current_policy(uniform):
    p = torch.tensor([.1, .3, .6], dtype=torch.float64)
    scores = p.log().reshape(1, 3, 1).requires_grad_()
    labels = torch.tensor([1., 1., 0.]).reshape_as(scores)
    loss = set_fit.set_loss(scores, labels, uniform=uniform)
    loss.backward()
    target = p.new_tensor([.5, .5, 0.] if uniform else [.25, .75, 0.])
    torch.testing.assert_close(scores.grad.flatten(), p - target)
    expected = -(math.log(.1) + math.log(.3)) / 2 if uniform else -math.log(.4)
    assert loss.item() == pytest.approx(expected)


@pytest.mark.parametrize("uniform", [False, True])
def test_empty_and_full_sets_give_no_gradient_even_beside_a_nearly_impossible_winner(uniform):
    scores = torch.tensor([[[1000., -5., 4.], [-1000., 9., 0.]]], requires_grad=True)
    labels = torch.tensor([[[0., 1., 0.], [1., 1., 0.]]])
    loss = set_fit.set_loss(scores, labels, uniform=uniform)
    loss.backward()
    assert loss.item() == pytest.approx(2000 / 3)
    torch.testing.assert_close(scores.grad, torch.tensor([[[1 / 3, 0., 0.], [-1 / 3, 0., 0.]]]))


def test_mass_ignores_how_the_same_total_is_split_among_two_successes():
    a, b = (torch.tensor(p).log().reshape(1, 3, 1) for p in ([.4, .4, .2], [.1, .7, .2]))
    labels = torch.tensor([[[1.], [1.], [0.]]])
    torch.testing.assert_close(set_fit.set_loss(a, labels, uniform=False), set_fit.set_loss(b, labels, uniform=False))
    assert set_fit.set_loss(a, labels, uniform=True) < set_fit.set_loss(b, labels, uniform=True)
