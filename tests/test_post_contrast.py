import numpy as np

from robot import post_contrast as post, post_evidence as evidence


def test_a_horizontal_shadow_is_not_an_upright_and_one_light_side_is_not_enough():
    grey = np.full((120, 160), 140.)
    grey[40:80] -= 30.
    grey[:80, :50] -= 60.
    scores, feet = post.scan(grey, "grey")
    assert not (scores >= 30).any() and not feet.any()
    grey[:80, 80:85] -= 60.
    scores, feet = post.scan(grey, "grey")
    u, v, widths = post.coordinates(feet)
    assert ((u == 330) & (v == 320) & (widths == 20)).any()
    assert not np.isfinite(scores[:, :, :5]).any()


def test_claw_and_bottom_of_image_do_not_supply_a_foot():
    grey = np.full((120, 160), 140.)
    grey[:, 79:84] = grey[:, 21:26] = 10.
    grey[post.HIDDEN] = 255.
    scores, feet = post.scan(grey, "grey")
    u, _, _ = post.coordinates(scores >= 30)
    assert 326 in u and 94 in u
    assert not feet.any()


def test_depth_order_is_local_and_an_unrelated_endpoint_does_not_count():
    z = np.full((120, 160), 2.)
    z[:84, 24:29] = 1.6
    score, feet = post.scan(z, "depth")
    scaled, again = post.scan(2 * z, "depth")
    np.testing.assert_allclose(score, scaled)
    np.testing.assert_array_equal(feet, again)
    label = dict(object="leg", left=99, right=110, row=314, foot="visible", foot_u=106, foot_v=336)
    masks = np.isfinite(score), score >= .08, feet
    rays = [dict(ray=5, u=106, v=366), dict(ray=4, u=133, v=336)]
    result = evidence.patch(label, masks, rays)
    assert result["upright"] and result["endpoints"] and not result["winners"]
    assert evidence.patch(label, masks, [dict(ray=5, u=106, v=336)])["winners"] == "5"


def test_manual_control_keeps_its_identity_even_if_the_end_leans_out_of_the_strip():
    label = dict(left=619, right=625, foot="visible", foot_u=618, foot_v=353)
    end = dict(u=618, v=353)
    assert evidence.source(label, end, "hand")
    assert not evidence.source(label, end, "grey")
    assert not evidence.source(label, dict(u=621, v=353), "hand")
