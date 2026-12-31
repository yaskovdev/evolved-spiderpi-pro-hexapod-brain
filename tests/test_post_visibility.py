import numpy as np

from robot import post_masks, post_visibility as visibility


def test_an_opaque_post_can_hide_the_centre_without_hiding_most_of_the_disc():
    forward = np.array([1., 0.])
    close = np.array([[.40, 0.]])
    far = np.array([[.80, 0.]])
    behind = np.array([[1.20, 0.]])
    assert not visibility.clear(forward[None], far)[0]
    assert visibility.clear(forward[None], behind)[0]
    for n in (32, 64):
        def fraction(posts):
            return visibility.fraction(forward, forward, posts, n)

        assert fraction(behind) == 1.
        assert fraction(close) < .5 < fraction(far) < 1.
        assert fraction(np.vstack([close, far])) == fraction(close)


def test_an_extra_exposure_only_restores_a_pair_within_the_confirmation_window():
    def counts(gap):
        frames = [dict(aperture=1, ray=int(i == 0), area=.6 if i in (0, gap) else .1, fine=.6,
                       raw=0, usable=0) for i in range(gap + 1)]
        return visibility.count(frames)

    near, late = counts(10), counts(11)
    assert near["half_extra"] == late["half_extra"] == 1
    assert near["half_pair"] and not near["ray_pair"] and not near["usable_pair"]
    assert not late["half_pair"]


def test_new_pairs_are_not_extra_looks_on_paths_that_already_had_a_pair():
    def walk(ray, area, departure=0):
        frames = [dict(aperture=1, ray=seen, area=value, fine=value, raw=0, usable=0)
                  for seen, value in zip(ray, area, strict=True)]
        return dict(room="centre", departure=departure, mark=None, **visibility.count(frames))

    rows = [walk([1, 0], [.7, .7]), walk([1, 1, 0], [.7, .7, .7]), walk([1, 1], [.3, .7], 1)]
    missing, departed = [r for r in visibility.summarize(rows) if r["rule"] == "half"]
    assert missing["gained"] == 1 and missing["extra_slots"] == 2 and missing["with_pair_extra"] == 1
    assert missing["lost"] == 0 and departed["lost"] == 1


def test_a_clipped_green_patch_cannot_place_a_mask_and_a_missing_strip_does_not_wrap():
    frame = np.zeros((90, 130, 3), np.uint8)
    frame[:60, :60] = (60, 150, 110)
    assert post_masks.patch(frame) is None
    frame[25:45, 80:120] = (60, 150, 110)
    centre, width, pixels = post_masks.patch(frame)
    assert centre == 100 and width == 40
    assert pixels[:60].sum() == 0
    lo, hi = post_masks.strip(centre, width, .5, .9, frame.shape[1])
    assert hi == frame.shape[1] and not pixels[lo:hi].any()


def test_one_position_keeps_one_vote_across_unequal_exposures():
    first = dict(film="disc-a-e100", phase=.5, colour="black", width=.5, visible=1, control=0,
                 parent=1, kept=1, usable=1, ray=0, fraction=.8)
    second = dict(first, film="disc-b-eauto", kept=0, usable=0, fraction=.1)
    rows = [first, first, dict(first, film="disc-a-eauto"), second, dict(second, parent=0, usable=1)]
    reports = post_masks.summarize(rows)
    ray, half = next(reports), next(reports)
    assert ray["error"] == .5 and ray["false_veto"] == 3
    assert half["error"] == 0. and half["better"] == 1 and half["new"] == 1
