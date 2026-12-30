from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from robot import post_pair_report as report, post_pair_trial as trial, return_body, return_scan
from spider import forage2d, landing, world2d


def test_only_the_second_post_changes_side():
    start = dict(dx=.8, dy=.6, heading=28.)
    for seed in range(trial.FIRST, trial.FIRST + trial.COUNT):
        a, b = [trial.scene(start, seed, "drag-silent-first-ghost", layout) for layout in trial.LAYOUTS]
        block, pose = divmod(seed - trial.FIRST, 12)
        d = 1.4 if block % 2 else 1.1
        np.testing.assert_allclose(a.initial, np.radians(28.) - np.arctan2(.6, .8))
        np.testing.assert_array_equal(a.initial, b.initial)
        np.testing.assert_allclose(a.centres[0, :, 0], np.array([.44, .72, 1.]) * d)
        y, z = a.centres[0, :2, 1] * (-1) ** (pose + block)
        assert .13 <= y <= .31 and .30 <= z <= .48
        reflected = a.centres.copy()
        reflected[0, 1, 1] *= -1.
        np.testing.assert_array_equal(reflected, b.centres)


@pytest.mark.parametrize("visible,enabled", [("both", [1, 1]), ("first", [1, 0]),
                                             ("second", [0, 1]), ("neither", [0, 0])])
def test_only_floor_rays_lose_the_post(monkeypatch, visible, enabled):
    start = dict(dx=1., dy=0., heading=0.)
    a = trial.scene(start, trial.FIRST, "mu34-ordinary-both-ghost", "across")
    b = trial.scene(start, trial.FIRST, f"mu34-ordinary-{visible}-ghost", "across")
    x, y = return_body.Body(a), return_body.Body(b)
    np.testing.assert_array_equal(x.m.geom_pos, y.m.geom_pos)
    np.testing.assert_array_equal(x.m.geom_size, y.m.geom_size)
    assert x.echo() == y.echo()
    seen = []
    ranges = forage2d.wall_ranges

    def observe(body, *args, **kwargs):
        seen.append(body.radii.copy())
        return ranges(body, *args, **kwargs)

    monkeypatch.setattr(forage2d, "wall_ranges", observe)
    for t in range(3):
        np.testing.assert_array_equal(a.sight(t)[1:], b.sight(t)[1:])
        np.testing.assert_array_equal(seen[-1], [[.025 * enabled[0], .025 * enabled[1], landing.DISC]])
        np.testing.assert_array_equal(b.body.radii, [[.025, .025, 0.]])


def test_same_departure_means_same_history_not_just_same_final_views(tmp_path):
    trace = dict(action=np.zeros((176, 4)), signal=np.zeros((37, 6)), decision=np.zeros((7, 18)))
    trace["action"][50:175, 3] = 1.
    trace["decision"][:, 0] = np.arange(1, 8) * 25
    trace["decision"][0, 11:13] = np.nan
    first = report.history(trace)
    trace["action"][175, 0] = 1.
    trace["signal"][:, 4] = .2
    assert report.same_inputs(first, report.history(trace))
    trace["signal"][1, 3] = 1.
    other = report.history(trace)
    assert not report.same_inputs(first, other)
    trace["signal"][1, 3] = 0.
    trace["decision"][-1, 11] = .01
    assert not report.same_inputs(first, report.history(trace))
    path = tmp_path / "departures.npz"
    key = ("drag-silent-first-ghost", "along", 332000)
    report.save(path, {key: first, (key[0], "across", key[-1]): other})
    assert report.same_inputs(first, report.load(path)[key])


def test_a_wrong_veto_is_detected_even_when_the_stop_matches():
    reports = np.zeros((return_scan.BLOCK, 4))
    reports[:, 3] = world2d.SONAR_MAX
    views = np.zeros((len(return_scan.LOOKS), 13))
    views[:, 4:11] = forage2d.WALL_REACH
    views[-1, 11] = 1.
    key = ("drag-silent-first-ghost", "across", 332000)
    group = {arm: dict(walk="a1", goal="0", bend="0.0", stop="rest", selected="spread") for arm in trial.ARMS}
    records = {key: (reports, views, np.zeros((125, 3)))}
    assert next(report.choices({key: group}, records))["residual"] == "spread"
    group["residual"]["selected"] = "regret"
    with pytest.raises(ValueError, match="unreproduced residual"):
        list(report.choices({key: group}, records))


def test_post_trades_are_not_counted_as_saves_and_opposite_layouts_are_paired():
    def row(post, bend):
        return dict(seed="332000", bend=str(bend), obstacle=post, touch=int(bool(post)), hit=1,
                    clean=int(not post), contact_s=float(bool(post)))

    batch = [dict(spread=row(a, 0.), residual=row(b, .12)) for a, b in
             (("leg0", "leg1"), ("", "leg1"), ("leg0", ""))]
    assert report.trades(batch, "residual") == dict(changed=3, saved=1, new=1, first_to_second=1,
                                                     second_to_first=0, new_second=1)
    assert not report.by_seed(batch, "spread").any()


def test_each_sector_switch_masks_one_post_and_preserves_all_other_sensors():
    def trace():
        return dict(action=np.zeros((1, 4)), q=np.zeros((2, 27)), signal=np.zeros((1, 6)),
                    decision=np.zeros((1, 18)))

    scans = {("drag", "silent", visible, "ghost"): {arm: trace() for arm in trial.ARMS}
             for visible in trial.MISSED}
    checks = list(report.switches(scans, "along", trial.FIRST))
    assert {(r["condition"].split("-")[2], r["other"].split("-")[2]) for r in checks} == {
        ("both", "first"), ("both", "second"), ("first", "neither"), ("second", "neither")}
    scans["drag", "silent", "first", "ghost"]["residual"]["signal"][0, 3] = .4
    with pytest.raises(AssertionError):
        list(report.switches(scans, "along", trial.FIRST))


def test_the_last_observation_before_impact_counts_but_not_the_motion_after_it():
    a = dict(action=np.zeros((27, 4)), q=np.zeros((28, 27)), signal=np.zeros((6, 6)),
             decision=np.zeros((1, 18)), touch=np.zeros(540))
    a["decision"][0, 0] = 25
    b = {k: v.copy() for k, v in a.items()}
    b["touch"][500] = 1
    b["q"][26, 1] = .01
    b["signal"][5, 4] = .4
    assert report.before_contact(a, b) == dict(first_s=1., same_reports=1, same_motion=1)
    b["signal"][5, 3] = .4
    assert not report.before_contact(a, b)["same_reports"]
    b["touch"][499] = 1
    assert report.before_contact(a, b)["same_reports"]


def test_the_film_reflects_the_physical_post_not_just_its_label(monkeypatch, tmp_path):
    from robot import leg_film

    start = dict(dx=1., dy=0., heading=0.)
    models = {k: trial.scene(start, trial.FIRST, "drag-silent-first-ghost", k).physics() for k in trial.LAYOUTS}
    positions = []

    def renderer(model, h, w):
        def update(data, *args, **kwargs):
            positions.append(data.geom("arena_leg1").xpos[1])

        return nullcontext(SimpleNamespace(update_scene=update, render=lambda: np.zeros((h, w, 3), np.uint8)))

    monkeypatch.setattr(leg_film.mujoco, "Renderer", renderer)
    writer = SimpleNamespace(stdin=BytesIO(), wait=lambda: 0)
    monkeypatch.setattr(leg_film.subprocess, "Popen", lambda *a, **kw: nullcontext(writer))
    parts = [(dict(layout=k, arm="still", stop="still", first_s=""), m.qpos0[None], np.empty((0, 4)), None)
             for k, m in models.items()]
    leg_film.render(models["along"], parts, tmp_path / "pair.gif", "332", "pair", "a1", layouts=models)
    y = models["along"].geom("arena_leg1").pos[1]
    np.testing.assert_allclose(positions, [y, -y])
