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
