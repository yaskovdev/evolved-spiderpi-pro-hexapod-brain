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


def test_checks_the_plan_against_its_rules():
    head = "| # | Item | Status | Where | Result |\n|---|---|---|---|---|\n"
    md = ("## Now\n\n" + head + "| 1 | a | running | exp5 | |\n| 2 | b | running | | |\n| 4 | c | applied | exp7 | |\n"
          "| 5 | d | waiting | #3, [exp9](Experiments#exp9) | |\n| 5 | e | waiting | | |\n"
          "## Log\n\n" + head + "| 6 | f | replaced | | instead of 2 |\n| 7 | g | replaced | | replaced by 9 |\n"
          "| 8 | h | running | exp5 | |\n| 9 | i | dropped | | |\n| 10 | j | applied |\n")
    texts = {"Experiments": "## Experiment 5: x\n", "Experiments-1-to-50": "## 7. y\n"}
    assert wiki_check.experiments(texts) == {5, 7}
    assert list(wiki_check.plan(md, {5, 7}, issues={1})) == [
        (6, "running, but not where"),
        (7, "status 'applied' under Now: waiting/running"),
        (8, "exp9 has no heading on the Experiments pages"),
        (8, "#3 is no issue or pull request"),
        (9, "item 5 again (line 8): numbers are never reused"),
        (14, "replaced, but not by which item ('replaced by N')"),
        (16, "status 'running' under Log: applied/dropped/replaced"),
        (18, "3 cells, not 5"),
        (0, "items 3 missing: closed ones stay in the Log")]


def test_experiments_from_465_need_a_cause_and_a_measure():
    md = ("## Experiment 464: old (planned)\nno fields\n"
          "## Experiment 465: new (planned)\n**Cause.** x\n```\n## not a heading\n```\n"
          "## Experiment 466: done\n**Cause.** x\n**Measure.** y\n### Actual\n")
    assert list(wiki_check.fields(md)) == [(3, "experiment 465 has no **Measure.**")]
