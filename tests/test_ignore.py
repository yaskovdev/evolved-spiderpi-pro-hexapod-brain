import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_links_to_the_main_trees_venv_and_runs_are_ignored(tmp_path):
    # A worktree's .venv and runs are links to the main tree's (pc/same_bits.sh). Once committed, such a link replaced
    # the main trees' own directories on pull and deleted them.
    tree = tmp_path / "tree"
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    shutil.copy(ROOT / ".gitignore", tree)
    for name in (".venv", "runs"):
        (tmp_path / "main" / name).mkdir(parents=True)
        (tree / name).symlink_to(tmp_path / "main" / name)
    added = subprocess.run(["git", "add", "-A", "--dry-run"], cwd=tree, check=True, capture_output=True,
                           text=True).stdout
    assert added.splitlines() == ["add '.gitignore'"]
