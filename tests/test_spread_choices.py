import numpy as np

from robot import rank_routes, spread_choices as choices, spread_report as report


def test_veto_compares_with_each_models_own_baseline_and_never_reranks_the_remaining_paths():
    members = np.zeros((3, len(rank_routes.MENU), 4))
    members[:, 1] = [1., 0., 1., 0.]
    members[:, 2] = [1., 0., 2., 0.]
    members[:, 2, 0] = [1., 1., -.125]
    members += np.array([10., 0., -10.])[:, None, None]
    assert rank_routes.select(members.mean(axis=0)) == rank_routes.MENU[2]
    assert rank_routes.select(choices.gate(members, "spread")) == rank_routes.MENU[2]
    assert rank_routes.select(choices.gate(members, "all")) == "spinhold"
    members[-1, 2, 0] -= 1.
    assert rank_routes.select(members.mean(axis=0)) == rank_routes.MENU[2]
    assert rank_routes.select(choices.gate(members, "spread")) == "spinhold"


def test_veto_sample_is_by_draw_not_by_sonar_mode_or_physical_side():
    rows = [dict(seed=s, layout=layout, rank="wide+72", spread=action)
            for layout, s, action in (("left-twin", 1, "wide+72"), ("right-twin", 1, "spinhold"),
                                      ("left-twin", 2, "spinhold"), ("right-twin", 2, "spinhold"),
                                      ("left-twin", 3, "spinhold"), ("ahead-chair", 4, "spinhold"))]
    assert list(choices.examples(rows)) == [1, 2, 5]


def test_random_retention_is_refit_per_family_and_echo_on_proposals_not_on_changed_gaits():
    def example(room, mode, propose, keep, gain):
        def motion(label, score):
            return dict(arm=label, layout=room, condition=mode, **dict.fromkeys(report.METRICS, score))
        ref, route = motion("spinhold", 0.), motion("straight", gain)
        return dict(spinhold=ref, rank=route if propose else ref, spread=route if keep else ref)

    batch = [example("ahead-chair", "both", True, True, 1.),
             example("away-chair", "both", True, False, 0.),
             example("away-chair", "both", False, False, 0.),
             example("ahead-gate", "both", True, True, 1.),
             example("ahead-chair", "mixed", True, False, 1.)]
    w = np.array([[1, 1, 1, 1, 1], [3, 1, 0, 0, 2], [0, 0, 6, 0, 0]])
    np.testing.assert_allclose(report.thin(batch, w)[:, 0], [1.5, 2.25, 0.])


def test_identical_inputs_get_the_same_thinning_coin_in_both_physical_worlds():
    def case(same):
        baseline = dict(arm="spinhold", clean="0")
        route = dict(arm="straight", clean="1")
        g = dict(spinhold=baseline, rank=route, spread=route if same else baseline)
        row = dict(mode="silent", same=int(same), common=1, **dict.fromkeys(report.ARMS, 0))
        row.update(rank=1, spread=int(same))
        return row, g, g

    samples = np.array([[1, 1], [0, 2], [2, 0]])
    scores = {r["subset"]: r for r in report.pair_scores([case(True), case(False)], samples)
              if r["arm"] == "thin"}
    assert scores["same"]["both_clean"] == .5
    assert scores["all"]["both_clean"] == .5 + .25
    assert scores["all"]["missed_common"] == 1.25
