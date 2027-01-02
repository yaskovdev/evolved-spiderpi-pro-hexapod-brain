import pytest

from spider import seeds

FLATS = ["worlds/flat.json", *(f"worlds/train/{n}.json" for n in range(1, 20)),
         *(f"worlds/test/{n}.json" for n in range(1, 11))]


def test_each_flat_and_world_has_its_own_arenas_in_each_range():
    for use in ("ratchet", "validation"):
        firsts = [seeds.cell_seed(use, f, w, 0) for f in FLATS for w in seeds.WORLDS]
        lasts = [seeds.cell_seed(use, f, w, seeds.CELL - 1) for f in FLATS for w in seeds.WORLDS]
        assert len(set(firsts)) == len(firsts)
        assert all(seeds.use_of(s) == use for s in firsts + lasts)
        assert all(a > b for a, b in zip(sorted(firsts)[1:], sorted(lasts)[:-1]))
    assert seeds.cell_seed("ratchet", "home", "nominal", 100) == 2_000_100
    assert seeds.cell_seed("ratchet", "3", "robust", 100) == seeds.cell_seed("ratchet", "worlds/train/3.json",
                                                                              "robust", 100)
    with pytest.raises(ValueError):
        seeds.cell_seed("ratchet", "home", "nominal", seeds.CELL)
    # Training flats 11 to 19 came after the test's: the seeds drawn before (home, 1 to 10, t1 to t10) stay.
    assert seeds.cell_seed("ratchet", "10", "robust", 0) == 2_210_000
    assert seeds.cell_seed("ratchet", "t1", "nominal", 0) == 2_220_000
    assert seeds.cell_seed("ratchet", "11", "nominal", 0) == 2_420_000

