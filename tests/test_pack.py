"""pc/pack.py, which pc/fetch.sh runs on a PC: python -m pytest tests/test_pack.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import pack  # noqa: E402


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
