from robot import command_horizon as horizon


def test_only_one_cut_spares_the_landings_and_keeps_the_last_push_at_the_clock_limits():
    def window(walk, peak, evidence="no contact seen", shift=0., action="sent"):
        return dict(walk=walk, peak=peak, evidence=evidence, shift=shift, method="grey", action=action)

    windows = [window("a1", 51), window("a2", 12), window("b4", 256, "uncertain"),
               window("b1", 256, action="proposal")]
    windows.extend(window(str(i), n) for i, n in enumerate((99, 70, 51, 15, 12, 0, 0, 0, 0)))
    for shift in (-.5, 0., .5):
        windows.extend(window(walk, n, "push", shift) for walk, n in
                       (("w3", 90), ("w5", 80), ("w6", 0 if shift else 75), ("w7", 52)))
    passes = [dict(horizon=2., evidence="clear", grey=n) for n in [90, 78, 51] + [0] * 13]
    passes.append(dict(horizon=2., evidence="uncertain", grey=256))
    rows = list(horizon.thresholds(windows, passes, "grey"))
    assert [r["cut"] for r in rows if r["quiet"] and r["timely"]] == [52]
    assert rows[52]["nominal"] == 3 and not rows[52]["seven"]
    for w in windows:
        if w["shift"] == .5 and w["walk"] in ("w5", "w7"):
            w["peak"] = 0
    assert not any(r["quiet"] and r["timely"] for r in horizon.thresholds(windows, passes, "grey"))
