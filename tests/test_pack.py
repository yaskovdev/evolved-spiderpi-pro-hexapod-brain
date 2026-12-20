"""pc/pack.py and pc/unpack.py, which pc/fetch.sh and pc/send.sh run on a PC: python -m pytest tests/test_pack.py."""
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import pack  # noqa: E402
import unpack  # noqa: E402


def test_the_files_of_runs_not_ended_are_left_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in ("runs/e/x.txt", "runs/e/x.tsv", "runs/e/done.tsv", "runs/r1/fitness.csv", "runs/r10/fitness.csv"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("1")
    tasks = {
        "1": {"status": {"Running": {}}, "command": "bash pc/job.sh -o runs/e/x.txt spider.planner2d score a.npz "
                                                    "--each runs/e/x.tsv"},
        "2": {"status": "Queued", "command": "bash pc/job.sh spider.distil --run runs/r1/"},
        "3": {"status": {"Done": {"result": "Success"}}, "command": "bash pc/job.sh --each runs/e/done.tsv"},
    }
    skip = pack.being_written(tasks)
    assert skip == {"runs/e/x.txt", "runs/e/x.tsv", "runs/r1"}
    take, left = pack.chosen(["runs/e", "runs/r*/fitness.csv", "runs/e/done.tsv"], skip)
    assert take == ["runs/e/done.tsv", "runs/r10/fitness.csv"]
    assert left == ["runs/e/x.tsv", "runs/e/x.txt", "runs/r1/fitness.csv"]


def test_unpack_takes_the_files_into_the_repo_and_refuses_a_name_outside(tmp_path):
    (tmp_path / "runs/r").mkdir(parents=True)
    (tmp_path / "runs/r/champion.npz").write_text("1")
    good, bad = tmp_path / "good.tgz", tmp_path / "bad.tgz"
    with tarfile.open(good, "w:gz") as tar:
        tar.add(tmp_path / "runs", arcname="runs")
    with tarfile.open(bad, "w:gz") as tar:
        tar.add(tmp_path / "runs/r/champion.npz", arcname="runs/r/champion.npz")
        tar.add(tmp_path / "runs/r/champion.npz", arcname="../outside.npz")
    repo = tmp_path / "repo"
    repo.mkdir()
    assert unpack.unpacked(good, repo) == ["runs/r/champion.npz"]
    assert (repo / "runs/r/champion.npz").read_text() == "1"
    (repo / "runs/r/champion.npz").unlink()
    with pytest.raises(SystemExit):
        unpack.unpacked(bad, repo)
    assert not (repo / "runs/r/champion.npz").exists() and not (tmp_path / "outside.npz").exists()
