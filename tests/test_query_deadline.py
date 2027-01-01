import pytest

from robot import query_deadline_report as report


def test_cumulative_clean_arrivals_wait_for_the_request_and_exclude_forced_and_touched_loads():
    batch = [dict(field=dict(seconds=s, clean=c, any_load=1)) for s, c in
             [(64., "0"), (64., "1"), (64.2, "1"), (70., "0"), (96., "1")]]
    counts = report.arrivals(batch, "field")
    assert counts[[63, 64, 65, 95, 96]].tolist() == [0, 1, 2, 2, 3]


def test_one_clean_one_strike_does_not_mean_the_pair_has_no_clean_path():
    def case(key, clean):
        paths, outcomes = {}, {}
        for clock in report.clocks.CLOCKS:
            paths[clock] = {"other"} if clock == "finish" else set()
            if clean:
                paths[clock].add("picked")
            outcomes[report.clocks.label(clock, "field")] = dict(arm="picked", goal="1", bend=".12",
                                                                 clean=clean, touch=1 - clean)
        return key, outcomes, paths

    pair = [case(("left", 1), 1), case(("right", 1), 0)]
    rows = {r["clock"]: r for r in report.paired({"same": pair}, ["field"])}
    assert rows["short"]["common"] == 0
    assert rows["finish"]["common"] == 1 and rows["finish"]["opposite"] == 1
    assert not rows["finish"]["clean"]
    pair[1][1]["field"]["arm"] = "other"
    with pytest.raises(ValueError, match="identical histories"):
        list(report.paired({"same": pair}, ["field"]))


def test_retry_can_keep_the_same_original_bend_without_a_common_fixed_path():
    def case(bend):
        r = dict(arm="spinhold", goal="1", bend=bend, clean="1", touch="0")
        outcomes = {report.clocks.label(c, "retry"): r for c in report.clocks.CLOCKS}
        return ("start", bend), outcomes, {c: set() for c in report.clocks.CLOCKS}

    pair = [case(".18"), case(".18")]
    rows = list(report.paired({"same": pair}, ["retry"]))
    assert all(r["clean"] and not r["common"] for r in rows)
    with pytest.raises(ValueError, match="identical histories"):
        list(report.paired({"same": [pair[0], case("-.18")]}, ["retry"]))
