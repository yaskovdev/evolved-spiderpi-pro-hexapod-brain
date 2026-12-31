import numpy as np

from robot import view_route_trial as trial


def test_check_sees_the_current_reading_but_not_the_next_action_or_hidden_echo():
    from robot import echo_clock, return_body

    tick = return_body.HZ
    poll = tick // echo_clock.EVERY
    track = dict(signal=np.zeros((poll + 2, 6)), action=np.zeros((tick + 1, 4)), decision=np.zeros((2, 18)))
    track["decision"][:, 11:13] = np.nan

    def stamp():
        return trial.fingerprint(trial.delivered(track, tick))

    original = stamp()
    track["signal"][poll, 4:] = .2, 1.
    track["signal"][poll + 1, 3] = .5
    track["action"][tick, 2] = -.5
    track["decision"][0, -1] = 1.
    track["decision"][1, 1] = 1.
    assert stamp() == original
    track["signal"][poll, 3] = .2
    assert stamp() != original
    track["signal"][poll, 3] = -0.
    assert stamp() == original
    track["decision"][0, 4] = .35
    assert stamp() != original


def test_a_cancelled_step_keeps_the_requested_route_only_after_a_blank_turn():
    from robot import view_route

    base = dict(bend="0.24", gain="hold-36")
    missed = dict(bend="", gain="")
    menus = dict(turn={"spinhold": base, "hold-36": object(), "straight": object()}, right1={"spinhold": missed})
    assert view_route.execution(menus, False, "left0", "straight") is menus["turn"]["hold-36"]
    assert view_route.execution(menus, True, "left0", "straight") is menus["turn"]["straight"]
    assert view_route.execution(menus, True, "right1", "straight") is missed
    assert view_route.execution(menus, True, "right1", "gain") is missed


def test_include_the_hold_control_only_if_there_was_a_veto_before_the_opening():
    from robot import view_route

    checks = [dict(delay=0, tick=425, left=None, right=None, reveal=None),
              dict(delay=1, tick=450, left=.04, right=None, reveal=1),
              dict(delay=2, tick=475, left=.12, right=.03, reveal=1)]
    assert view_route.schedules(checks) == dict(turn=None, left1=450, pause1=450, left2=475, right2=475)
    checks[0].update(right=.14, reveal=-1)
    assert view_route.schedules(checks) == dict(turn=None, right0=425, left1=450, left2=475, right2=475)


def test_the_survey_binds_every_check_and_control_to_its_original_flank(tmp_path):
    from zipfile import ZipFile

    import pytest

    from robot import view_route_fixed as fixed
    from robot.mat_replay import write

    survey = tmp_path / "survey.zip"
    row = dict(room="centre", condition="view-mid-both", layout="left-block", seed=1, arm="slow", digest="first")
    with ZipFile(survey, "w") as archive:
        for name, records in (("blocks", [dict(seed=1, block=1)]), ("offers", [dict(tick=425)]), ("digests", [row])):
            path = tmp_path / f"{name}.tsv"
            write(path, records)
            archive.write(path, "exp429/" + path.name)
    write(tmp_path / "controls.tsv", [dict(row, hit=0)])
    fixed.check_survey(tmp_path, survey)
    for change in (dict(layout="right-block"), dict(digest="second")):
        write(tmp_path / "controls.tsv", [dict(row, **change)])
        with pytest.raises(ValueError, match="control differs"):
            fixed.check_survey(tmp_path, survey)
    write(tmp_path / "controls.tsv", [row])
    write(tmp_path / "offers.tsv", [dict(tick=450)])
    with pytest.raises(ValueError, match="offers.tsv"):
        fixed.check_survey(tmp_path, survey)


def test_fixed_search_and_route_are_ranked_as_a_pair_not_as_two_independent_decisions():
    from robot import search_menu_fixed, view_route_fixed

    hit = dict(clean=1, touch=0, contact_s=0.)
    miss = dict(clean=0, touch=0, contact_s=0.)
    base = dict(miss, bend=".1", gain="spinhold")
    menus = dict(turn=dict(spinhold=base, straight=miss), left0=dict(spinhold=base, straight=hit))
    g = dict(offers=[{}], menus=menus, turn=base)
    actions = tuple((s, r) for s in ("turn", "left0") for r in ("gain", "straight"))
    case = view_route_fixed.alternatives(g, actions)
    assert search_menu_fixed.fit({1: [(case, case)], 2: None}, [1], actions) == ("left0", "straight")


def flank(*, turn=(), **steps):
    from robot import view_route_pairs as pairs

    menus = {}
    for schedule, clean in dict(turn=turn, **steps).items():
        tick = "" if schedule == "turn" else str(425 + int(schedule[-1]) * 25)
        menus[schedule] = {a: dict(clean=int(a in clean), hit=int(a in clean), touch=int(a not in clean),
                                   tick=tick, inputs="same", gain="straight", bend=".24")
                           for a in ("spinhold", "straight", "hold+36", "hold-36")}
    return dict(menus=menus, offers=[dict(prefix="same")], **dict.fromkeys(pairs.POLICIES, menus["turn"]["straight"]))


def test_distinguish_learning_the_route_from_knowing_the_side_before_or_after_the_search():
    from robot import view_route_pairs as pairs

    a = flank(left0=["hold+36"])
    b = flank(left0=["hold-36"])
    c = flank(right0=["hold+36"])
    d = pairs.compare((a, a))
    assert d["common"] and d["rescued"] and d["first"] and not d["view"]
    d = pairs.compare((a, b))
    assert not d["either"] and d["split"] and d["same_split"] and not d["extra_original"]
    d = pairs.compare((a, c))
    assert d["separate"] and not d["split"]
    original = flank(turn=["spinhold"])
    d = pairs.compare((original, original))
    assert d["split"] and d["extra_original"] and not d["common"]


def test_do_not_count_a_pause_or_a_veto_as_a_shared_step_or_an_earlier_opening():
    from robot import view_route_pairs as pairs

    a = flank(left0=[], left2=["hold+36"], pause0=["straight"])
    b = flank(left2=["hold+36"], pause0=["straight"])
    d = pairs.compare((a, b))
    assert d["timing"] and not d["view"] and not d["first"]
    b["menus"]["left2"]["spinhold"]["tick"] = "500"
    assert not pairs.compare((a, b))["split"]
    b["menus"].pop("left2")
    d = pairs.compare((a, b))
    assert not d["separate"] and d["right"] == "miss"


def test_movies_and_replays_use_the_same_held_out_choice_not_the_one_winning_draw(tmp_path, monkeypatch):
    import pytest

    from robot import rank_routes, view_route_fixed as fixed, view_route_replay as online, view_route_report as report
    from robot.mat_replay import write

    monkeypatch.setattr(trial, "SEEDS", range(16))
    monkeypatch.setattr(trial, "ROOMS", ("centre",))
    starts, offers, rolls = {}, [], []
    for room, (_, layout, seed) in trial.starts(trial.SEEDS):
        tag = dict(room=room, layout=layout, seed=seed)
        offers.append(tag)
        menus = {}
        for schedule in ("turn", "left0"):
            menu = menus[schedule] = {}
            for arm in rank_routes.MENU:
                clean = int(seed == 0 and schedule == "left0" and arm == "straight")
                r = dict(tag, schedule=schedule, arm=arm, clean=clean, touch=0, contact_s=0, gain="spinhold")
                rolls.append(r)
                menu[arm] = dict(dict.fromkeys(report.prior.METRICS, 0), **r, bend=".1", digest=arm)
        starts[room, layout, seed] = dict(offers=[tag], menus=menus, turn=menus["turn"]["spinhold"])
    write(tmp_path / "offers.tsv", offers)
    write(tmp_path / "returns.tsv", rolls)
    frozen = fixed.freeze(starts, tmp_path, verify=False)
    assert frozen[0][1:] == ("turn", "gain")
    assert all(r[1:] == ("left0", "straight") for r in frozen.values() if r[0] != frozen[0][0])
    with pytest.raises(ValueError, match="independent ranking"):
        fixed.audit(tmp_path, {**frozen, 0: (frozen[0][0], "left0", "straight")})
    monkeypatch.setattr(fixed, "collect", lambda path: starts)
    _, movies = report.locked(tmp_path)
    requests = online.assignments(tmp_path / "fixed.tsv")
    assert all(requests[r["seed"]] == (r["request"], r["route"]) for r in movies)
    assert not any(r["clean"] for r in movies)


def test_a_complete_set_of_replays_cannot_trade_draws_between_the_original_shards(tmp_path, monkeypatch):
    import pytest

    from robot import view_route_replay as online
    from robot.mat_replay import write

    monkeypatch.setattr(trial, "SEEDS", range(8))
    starts = {}
    shards = [tmp_path / "first", tmp_path / "last"]
    write(tmp_path / "fixed.tsv", [dict(route="straight")])
    for shard, seeds in zip(shards, (range(4), range(4, 8))):
        shard.mkdir()
        write(shard / "fixed.tsv", [dict(route="straight")])
        write(shard / "controls.tsv", [dict(seed=s) for s in seeds])
        records = []
        for room, (_, layout, seed) in trial.starts(seeds):
            g = starts[room, layout, seed] = {}
            for policy in ("constant", *online.REFERENCES):
                digest = f"{room}-{layout}-{seed}-{policy}"
                g[policy] = dict(arm="straight", bend=".1", schedule="turn", digest=digest)
                records.append(dict(room=room, layout=layout, seed=seed, policy=policy,
                                    path="straight", schedule="turn", digest=digest))
        write(shard / "online.tsv", records)
    online.merge(starts, tmp_path, shards[::-1])
    first, last = shards
    write(first / "fixed.tsv", [dict(route="gain")])
    with pytest.raises(ValueError, match="changed lock"):
        online.merge(starts, tmp_path, shards)
    write(first / "fixed.tsv", [dict(route="straight")])
    (first / "online.tsv").replace(tmp_path / "first.tsv")
    (last / "online.tsv").replace(first / "online.tsv")
    (tmp_path / "first.tsv").replace(last / "online.tsv")
    with pytest.raises(ValueError, match="unexpected"):
        online.merge(starts, tmp_path, shards)
