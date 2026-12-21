import subprocess

import pytest

from spider import wiki_check


def test_anchors_are_githubs():
    md = ("## 108. The camera's ranges in the teacher's map (2026-12-15, done: they save it, 85 % of knowing the walls)\n"
          "```\n## Not a heading\n```\n**Actual.** text\n### Actual\n## Actual\n")
    assert wiki_check.anchors(md) == [
        "108-the-cameras-ranges-in-the-teachers-map-2026-12-15-done-they-save-it-85--of-knowing-the-walls",
        "actual", "actual-1"]


def test_finds_the_links_that_no_longer_resolve_and_a_page_too_long(tmp_path, capsys):
    url = "https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain/wiki/"
    (tmp_path / "A.md").write_text(f"# A\nSee [it](B#old-title), [here](#a), [B](B), `[x](C)` and {url}C#a.\n"
                                   f"Also {url}B#new-title.\n")
    (tmp_path / "B.md").write_text("# New title\n" + "x" * wiki_check.LIMIT)
    with pytest.raises(SystemExit) as end:
        wiki_check.main([str(tmp_path)])
    assert end.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"B: {wiki_check.LIMIT + 12} bytes")
    assert lines[1:] == ["A:2: no B#old-title", "A:2: no C#a", "2 pages, 5 links to them, 3 problems"]


def test_checks_how_the_lines_not_pushed_lie(tmp_path, capsys):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                       capture_output=True)
    old = "x" * 130 + "\n"
    (tmp_path / "A.md").write_text(old)
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "old")
    (tmp_path / "A.md").write_text(old + "\nA paragraph that wraps, its next line starting as a list item does:\n"
                                   "- so it shows as one.\n\n- A list's item\n- and the next item, as meant,\n"
                                   "  + 0.46 wrapped in an item.\n\n![" + "i" * 130 + "](images/a.png)\n"
                                   + "y " * 60 + "y\n" + "[" + "w" * 130 + "](B),\n")
    (tmp_path / "B.md").write_text("A page git does not track yet: all its lines are new\n> as this one.\n\n"
                                   "| " + "t" * 130 + " |\n\n- An item with a table:\n\n  | a |\n  |---|\n\n"
                                   "  and a paragraph after it,\n- then the next item, as meant.\n")
    with pytest.raises(SystemExit) as end:
        wiki_check.main([str(tmp_path), "--since", "HEAD"])
    assert end.value.code == 1
    wrapped = "shows as a list item, a quote or a heading"
    assert capsys.readouterr().out.splitlines() == [
        f"A:4: a wrapped line starting with '-' {wrapped}", f"A:8: a wrapped line starting with '+' {wrapped}",
        "A:11: 121 characters, more than 120", f"B:2: a wrapped line starting with '>' {wrapped}",
        "2 pages, 1 links to them, 23 new lines, 4 problems"]
