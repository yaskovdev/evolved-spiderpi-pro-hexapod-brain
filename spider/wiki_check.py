"""
Checks the wiki's clone (one Markdown file per page) for what GitHub would show wrong: a page longer than the first
512,000 bytes, which is all it shows of one, and a link to a page or a heading (Page#anchor) that is not there, as
when an experiment's heading gains its verdict. With --issues, also the links to the wiki in the repository's issues,
pull requests and their comments (gh). The lines not pushed yet (git diff against --since, the working tree included)
are checked for how they lie too: none longer than 120 characters but an image's or a table's row or a line of one
word, such as a link with a long anchor (none of them wraps), and no wrapped line that GitHub would show as a list
item, a quote or a heading (a paragraph's line starting with "- " or "1. ", or any starting with "+ ", "> " or "# ").
The Plan page's tables are checked against its rules (plan): every row five cells, numbers unique and none skipped,
a known status (open ones under Now, closed ones under Log), a running item says where, a replaced one which item
replaced it, and every expN named is an experiment's heading (on the Experiments pages); with --issues, every #N an
issue or a pull request. Every experiment from FIELDS_FROM on has the fields **Cause.** and **Measure.**
(AGENTS.md, task-and-progress.md).
`python -m spider.wiki_check WIKI [--issues] [--since COMMIT]` exits 1 on a problem.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from urllib.parse import unquote

LIMIT = 512_000
NEAR = 0.9
REPO = "yaskovdev/evolved-spiderpi-pro-hexapod-brain"
HEAD = re.compile(r"^(#{1,6}) +(.*?) *#* *$")
RELATIVE = re.compile(r"\]\(([A-Za-z0-9_-]*)(?:#([^)\s]+))?\)")
WIKI_URL = re.compile(r"https://github\.com/" + re.escape(REPO) + r"/wiki/([A-Za-z0-9_-]*)(?:#([^)\s>\"'\]]+))?")
WIDTH = 120
ITEM = re.compile(r"(?:[-*+]|[0-9]+\.)(?: |$)")
INTERRUPT = re.compile(r" {0,3}(?:\+ |>|#{1,6}(?: |$))")
EXPERIMENT = re.compile(r"^## (?:Experiment )?([0-9]+)[.:] ")
OPEN = ("waiting", "running")
CLOSED = ("applied", "dropped", "replaced")
FIELDS_FROM = 465
FIELDS = ("**Cause.**", "**Measure.**")


def plain(text):
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"\1", text)
    return text


def slug(text):
    """GitHub's anchor of a heading: lower case, only letters, decimal digits, spaces (as -), - and _ kept."""
    s = plain(text).strip().lower()
    s = "".join(c for c in s if c in " -_" or (c.isalnum() and not (c.isnumeric() and not c.isdecimal())))
    return s.replace(" ", "-")


def outside_fences(md):
    """(line number, line) of the page outside fenced code."""
    fence = False
    for i, line in enumerate(md.split("\n")):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence:
            yield i + 1, line


def anchors(md):
    """The anchors GitHub gives the page's headings, in order, a repeated one numbered (-1, -2)."""
    seen, out = {}, []
    for _, line in outside_fences(md):
        m = HEAD.match(line)
        if m:
            base = slug(m.group(2))
            n = seen.get(base, 0)
            out.append(base if n == 0 else f"{base}-{n}")
            seen[base] = n + 1
    return out


def url_links(text):
    """(page, anchor) of every full URL of a wiki page in the text, without a sentence's closing punctuation."""
    for page, anchor in WIKI_URL.findall(text or ""):
        yield page or "Home", anchor.rstrip(".,;:!?")


def wiki_links(texts):
    """(where, page, anchor) of every link to a wiki page in the pages (texts: page name: Markdown)."""
    for name, md in texts.items():
        for n, line in outside_fences(md):
            line = re.sub(r"`[^`]*`", "", line)
            for page, anchor in RELATIVE.findall(line):
                yield f"{name}:{n}", page or name, anchor
            for page, anchor in url_links(line):
                yield f"{name}:{n}", page, anchor


def issue_links():
    """(where, page, anchor) of every link to the wiki in the repository's issues, pull requests and comments."""
    for path in (f"repos/{REPO}/issues?state=all&per_page=100", f"repos/{REPO}/issues/comments?per_page=100"):
        out = subprocess.run(["gh", "api", "--paginate", path, "--jq", ".[] | {url: .html_url, body}"],
                             capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            item = json.loads(line)
            for page, anchor in url_links(item["body"]):
                yield item["url"], page, anchor


def new_lines(wiki, since):
    """{page name: the numbers of its lines new since the commit (None: all, a page git does not track yet)}, the
    working tree included; None if git cannot tell (not a clone, or no such commit)."""
    def git(*args):
        return subprocess.run(["git", "-C", wiki, *args, "--", "*.md"], capture_output=True, text=True)
    diff = git("diff", "-U0", "--no-color", since)
    if diff.returncode:
        return None
    lines, page = {}, None
    for line in diff.stdout.splitlines():
        if line.startswith("+++ "):
            page = line[6:-3] if line.startswith("+++ b/") else None
        hunk = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)
        if hunk and page:
            first = int(hunk[1])
            lines.setdefault(page, set()).update(range(first, first + int(hunk[2] or 1)))
    for f in git("ls-files", "--others", "--exclude-standard").stdout.split():
        lines[f[:-3]] = None
    return lines


def layout(md, numbers=None):
    """(line number, problem) of the page's lines (numbers: only those; None: all) that GitHub would not show as lines
    of the paragraph or list item they wrap: longer than WIDTH characters (an image's or a table's row or a line of one
    word may be: none of them wraps), or a wrapped line that starts a list item (in a paragraph), a quote or a
    heading."""
    previous, in_list = (0, ""), False
    for n, line in outside_fences(md):
        text = line.lstrip()
        follows = previous[0] == n - 1 and previous[1].strip() and not previous[1].lstrip().startswith("|")
        if not follows and text:
            # A block indented under a list's item (a table, a paragraph after a blank line) is still in its list.
            in_list = bool(ITEM.match(text)) or in_list and line.startswith("  ")
        if text and (numbers is None or n in numbers):
            if len(line) > WIDTH and not text.startswith(("![", "|")) and " " in text.rstrip():
                yield n, f"{len(line)} characters, more than {WIDTH}"
            if follows and (INTERRUPT.match(line) or (ITEM.match(text) and not in_list)):
                yield n, f"a wrapped line starting with {text.split()[0]!r} shows as a list item, a quote or a heading"
        previous = (n, line)


def experiments(texts):
    """The numbers of the experiments with a heading on the Experiments pages."""
    return {int(m[1]) for name, md in texts.items() if name.startswith("Experiments")
            for _, line in outside_fences(md) for m in [EXPERIMENT.match(line)] if m}


def fields(md):
    """(line number, problem) of the experiments from FIELDS_FROM on that lack one of FIELDS."""
    heads = [(n, int(m[1])) for n, line in outside_fences(md) for m in [EXPERIMENT.match(line)] if m]
    lines = md.splitlines()
    ends = [n for n, line in outside_fences(md) if line.startswith("## ")] + [len(lines) + 1]
    for n, number in heads:
        if number < FIELDS_FROM:
            continue
        end = min(e for e in ends if e > n)
        body = "\n".join(lines[n:end - 1])
        for field in FIELDS:
            if field not in body:
                yield n, f"experiment {number} has no {field}"


def plan(md, known, issues=None):
    """(line number, problem) of the Plan page's tables (see the module's doc): known, the experiments' numbers;
    issues, the issues' and pull requests' numbers (None: not checked)."""
    section, numbers = None, {}
    for n, line in outside_fences(md):
        if line.startswith("## "):
            section = line[3:].strip()
        if section not in ("Now", "Log") or not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "#":
            continue
        if len(cells) != 5:
            yield n, f"{len(cells)} cells, not 5"
            continue
        number, item, status, where, result = cells
        if not number.isdigit():
            yield n, f"item number {number!r} is not a number"
        elif int(number) in numbers:
            yield n, f"item {number} again (line {numbers[int(number)]}): numbers are never reused"
        else:
            numbers[int(number)] = n
        if status not in (OPEN if section == "Now" else CLOSED):
            yield n, f"status {status!r} under {section}: {'/'.join(OPEN if section == 'Now' else CLOSED)}"
        if status == "running" and not where:
            yield n, "running, but not where"
        if status == "replaced":
            by = re.search(r"replaced by ([0-9]+)", result)
            if not by:
                yield n, "replaced, but not by which item ('replaced by N')"
            elif int(by[1]) not in numbers and f"| {by[1]} |" not in md:
                yield n, f"replaced by {by[1]}, which is not in the plan"
        text = re.sub(r"\]\([^)]*\)", "]", line)
        for e in re.findall(r"\bexp([0-9]+)[a-z]*\b", text):
            if int(e) not in known:
                yield n, f"exp{e} has no heading on the Experiments pages"
        for i in re.findall(r"(?<![\w/])#([0-9]+)\b", text):
            if issues is not None and int(i) not in issues:
                yield n, f"#{i} is no issue or pull request"
    if numbers:
        skipped = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
        if skipped:
            yield 0, f"items {', '.join(map(str, skipped))} missing: closed ones stay in the Log"


def issue_numbers():
    """The numbers of the repository's issues and pull requests."""
    out = subprocess.run(["gh", "api", "--paginate", f"repos/{REPO}/issues?state=all&per_page=100", "--jq",
                          ".[].number"], capture_output=True, text=True, check=True).stdout
    return {int(x) for x in out.split()}


def broken(links, known):
    """The links to a page or an anchor not known (page name in lower case: its anchors)."""
    for where, page, anchor in links:
        have = known.get(page.lower())
        if have is None or (anchor and unquote(anchor) not in have):
            yield where, page, anchor


def main(argv=None):
    parser = argparse.ArgumentParser(description="Checks the wiki's page sizes and links (see the module's doc).")
    parser.add_argument("wiki", help="the wiki's clone")
    parser.add_argument("--issues", action="store_true", help="also the links in the issues and their comments (gh)")
    parser.add_argument("--since", default="@{upstream}",
                        help="check how the lines new since this commit lie (default: those not pushed yet)")
    args = parser.parse_args(argv)
    texts = {f[:-3]: open(os.path.join(args.wiki, f), encoding="utf-8").read()
             for f in sorted(os.listdir(args.wiki)) if f.endswith(".md")}
    known = {name.lower(): set(anchors(md)) for name, md in texts.items()}
    problems = 0
    for name, md in texts.items():
        size = len(md.encode())
        if size > NEAR * LIMIT:
            print(f"{name}: {size} bytes; GitHub shows only the first {LIMIT}: split it (AGENTS.md)")
            problems += size > LIMIT
    links = list(wiki_links(texts)) + (list(issue_links()) if args.issues else [])
    for where, page, anchor in broken(links, known):
        print(f"{where}: no {page}#{anchor}" if anchor else f"{where}: no page {page}")
        problems += 1
    for name, md in texts.items():
        if name.startswith("Experiments"):
            for n, problem in fields(md):
                print(f"{name}:{n}: {problem}")
                problems += 1
    if "Plan" in texts:
        for n, problem in plan(texts["Plan"], experiments(texts), issue_numbers() if args.issues else None):
            print(f"Plan:{n}: {problem}")
            problems += 1
    new = new_lines(args.wiki, args.since)
    if new is None:
        print(f"git cannot tell the lines new since {args.since}: how lines lie is not checked", file=sys.stderr)
    checked = 0
    for name, numbers in sorted((new or {}).items()):
        md = texts.get(name, "")
        checked += len(md.splitlines()) if numbers is None else len(numbers)
        for n, problem in layout(md, numbers):
            print(f"{name}:{n}: {problem}")
            problems += 1
    lines = "" if new is None else f", {checked} new lines"
    print(f"{len(texts)} pages, {len(links)} links to them{lines}, {problems} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
