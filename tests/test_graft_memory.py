import json

import numpy as np
import pytest

from spider import graft_memory, planner2d


def brain(path, fill, forgetting=True, near=True):
    path.mkdir()
    size = planner2d.reflex_size(True, True, forgetting, hidden=16, near=near, sleep=True)
    np.savez(path / "champion.npz", params=np.full(size, fill), generation=3)
    (path / "args.json").write_text(json.dumps({"hidden": 16, "sleep": True, "seconds": 7200.0}))
    return path / "champion.npz"


def test_graft_memory_takes_only_the_donors_forgetting_params(tmp_path):
    pupil, teacher = brain(tmp_path / "pupil", 1.0), brain(tmp_path / "teacher", 2.0, near=False)
    graft_memory.main([str(pupil), str(teacher), str(tmp_path / "out")])
    with np.load(tmp_path / "out" / "champion.npz") as got:
        assert got["params"].size == np.load(pupil)["params"].size and got["generation"] == 3
        assert (got["params"][:-2] == 1.0).all() and (got["params"][-2:] == 2.0).all()
    assert json.loads((tmp_path / "out" / "args.json").read_text())["seconds"] == 7200.0
    assert (tmp_path / "out" / "launches.txt").exists()


def test_graft_memory_refuses_a_brain_whose_memory_does_not_forget(tmp_path):
    with pytest.raises(SystemExit):
        graft_memory.main([str(brain(tmp_path / "pupil", 1.0, forgetting=False)),
                           str(brain(tmp_path / "teacher", 2.0)), str(tmp_path / "out")])


def test_graft_memory_sets_the_first_wait_and_its_factor(tmp_path):
    pupil, teacher = brain(tmp_path / "pupil", 1.0), brain(tmp_path / "teacher", 2.0)
    graft_memory.main([str(pupil), str(tmp_path / "set"), "--hold", "900", "--factor", "1.2"])
    graft_memory.main([str(pupil), str(teacher), str(tmp_path / "factor"), "--factor", "1.5"])
    with np.load(tmp_path / "set" / "champion.npz") as got:
        regrow, growth = graft_memory.memory(got["params"])
        assert (got["params"][:-2] == 1.0).all()
        assert regrow * np.exp(growth) == pytest.approx(900) and np.exp(growth) == pytest.approx(1.2)
    regrow, growth = graft_memory.memory(np.load(tmp_path / "factor" / "champion.npz")["params"])
    first = 60 * np.logaddexp(0.0, 2.0) * np.exp(2.0)
    assert regrow * np.exp(growth) == pytest.approx(first) and np.exp(growth) == pytest.approx(1.5)
    with pytest.raises(SystemExit):
        graft_memory.main([str(pupil), str(tmp_path / "nothing")])
