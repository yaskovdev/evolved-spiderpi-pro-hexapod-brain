"""
Checks the wiki's clone (one Markdown file per page) for what GitHub would show wrong: a page longer than the first
512,000 bytes, which is all it shows of one, and a link to a page or a heading (Page#anchor) that is not there, as
when an experiment's heading gains its verdict. With --issues, also the links to the wiki in the repository's issues,
pull requests and their comments (gh). `python -m spider.wiki_check WIKI [--issues]` exits 1 on a problem.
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
    print(f"{len(texts)} pages, {len(links)} links to them, {problems} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
