"""Build the GitHub Pages site in ``docs/`` from the repository's Markdown.

The root Markdown files stay the single source of truth; this script renders
them to static HTML with a shared navigation bar and copies the replay. Run
it after editing any of them:

    python tools/build_site.py

Requires the optional ``site`` extra (``pip install -e .[site]``), which only
adds the ``markdown`` package. The output is plain HTML (``docs/.nojekyll``
turns off Jekyll), so GitHub Pages serves it as is: in the repository
settings choose Pages > Deploy from a branch > ``/docs``.
"""

from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
REPO_URL = "https://github.com/austinmilt/neurofeedback"
REPLAY_SRC = ROOT / "results" / "compare_s10000_auto70_vs_bo.html"
SITE_TITLE = "nfsim: choosing neurofeedback rules with a simulated patient"

# (output file, nav label, source markdown or None for the overview)
PAGES = [
    ("index.html", "Overview", None),
    ("results.html", "Results", "RESULTS.md"),
    ("evaluation.html", "Full tables", "results/evaluation.md"),
    ("design.html", "Design", "DESIGN.md"),
    ("getting-started.html", "Getting started", "README.md"),
]

# Link targets in the Markdown sources, rewritten to site pages.
LINKS = {
    "IDIOTS.md": "index.html",
    "RESULTS.md": "results.html",
    "results/evaluation.md": "evaluation.html",
    "DESIGN.md": "design.html",
    "README.md": "getting-started.html",
    "results/compare_s10000_auto70_vs_bo.html": "replay.html",
}

INTRO = """\
Neurofeedback lets a person watch a game driven by their own brain activity
and, with practice, learn to steer that activity on their own. How well it
works depends on the feedback rule (how often to reward, how strongly, whether
to penalise), and that rule is usually fixed by hand and the same for
everyone. This project builds a simulated patient whose true learning,
fatigue and "cheating" are known exactly, uses it to test an algorithm that
picks the rule for each person from what a clinic could actually measure, and
compares that algorithm with the standard clinical rule, random trial and
error, and an all-knowing oracle. Everything here is simulated; none of it is
evidence about real people, and none of it should be used to treat anyone.
"""

REPO_BLURB = (
    '<p class="repo-link">Code, data and full documentation: '
    '<a href="{url}">{short}</a>. Free to use under the '
    '<a href="{url}/blob/HEAD/LICENSE">MIT No Attribution</a> license.</p>'
)

REPLAY_FIGURE = """
<figure class="replay">
  <iframe src="replay.html#t=7700&amp;win=session" title="Replay: standard rule vs optimiser on one simulated subject" loading="lazy"></iframe>
  <figcaption>
    <strong>Replay.</strong> One simulated subject, session 9 of 10: the standard
    70% rule (left) against the optimiser (right) on the same subject and the
    same noise. Press Play, change the speed or window, or drag the scrubber.
    The dashed amber boxes are the hidden ground truth (true skill and fatigue)
    that the optimiser never sees; untick "Show ground truth" to see only what
    it sees. <a href="replay.html#t=7700&amp;win=session">Open the replay full screen</a>.
  </figcaption>
</figure>
"""


def _indent_for_python_markdown(text: str) -> str:
    """The sources use 2- and 3-space list indentation (CommonMark style);
    Python-Markdown needs 4. Double leading spaces outside code fences."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            out.append(line)
            continue
        if not fenced and line.startswith(" ") and line.strip():
            n = len(line) - len(line.lstrip(" "))
            line = " " * (2 * n) + line.lstrip(" ")
        out.append(line)
    return "\n".join(out) + "\n"


def render(md_text: str) -> tuple[str, list[dict]]:
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"], extension_configs={"toc": {"toc_depth": "2"}})
    body = md.convert(_indent_for_python_markdown(md_text))
    return body, md.toc_tokens


def rewrite_links(body: str) -> str:
    def fix(m: re.Match) -> str:
        target = html.unescape(m.group(1))
        path, _, frag = target.partition("#")
        if path in LINKS:
            new = LINKS[path] + (f"#{frag}" if frag else "")
        elif path and not re.match(r"^[a-z]+:|^#", path) and (ROOT / path).exists():
            new = f"{REPO_URL}/blob/HEAD/{path}" + (f"#{frag}" if frag else "")
        else:
            new = target
        return f'href="{html.escape(new, quote=True)}"'

    return re.sub(r'href="([^"]*)"', fix, body)


def wrap_tables(body: str) -> str:
    return body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")


def demote_headings(body: str, by: int = 1) -> str:
    def fix(m: re.Match) -> str:
        level = min(6, int(m.group(2)) + by)
        return f"<{m.group(1)}h{level}"

    return re.sub(r"<(/?)h([1-6])", fix, body)


def toc_html(tokens: list[dict], level: int) -> str:
    """List of every heading at ``level`` (a flat 'on this page' menu)."""

    def walk(ts: list[dict]):
        for t in ts:
            if t["level"] == level:
                yield t
            yield from walk(t.get("children", []))

    items = [f'<li><a href="#{t["id"]}">{t["name"]}</a></li>' for t in walk(tokens)]
    return f"<ul>{''.join(items)}</ul>" if len(items) > 2 else ""


def page(filename: str, title: str, body: str, toc: str = "") -> str:
    nav = "".join(
        f'<a href="{f}"{" aria-current=\"page\"" if f == filename else ""}>{label}</a>' for f, label, _ in PAGES
    )
    nav += '<a href="replay.html" class="ext">Replay</a>'
    nav += f'<a href="{REPO_URL}" class="ext">GitHub</a>'
    contents = f'<details class="toc"><summary>On this page</summary>{toc}</details>' if toc else ""
    # The menu goes where the page asks for it, otherwise right after the title.
    if "<!--TOC-->" in body:
        body = body.replace("<!--TOC-->", contents, 1)
    elif "</h1>" in body:
        body = body.replace("</h1>", "</h1>\n" + contents, 1)
    else:
        body = contents + body
    main_class = "prose overview" if filename == "index.html" else "prose"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="site">
  <div class="bar">
    <a class="brand" href="index.html">nfsim</a>
    <nav aria-label="Site">{nav}</nav>
  </div>
</header>
<main class="{main_class}">
{body}
</main>
<footer class="site">
  <p>Research sandbox. All data are simulated; not clinical software.
  Source: <a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>
  (MIT No Attribution license).
  This site is generated from the repository's Markdown by <code>tools/build_site.py</code>.</p>
</footer>
</body>
</html>
"""


def build() -> list[Path]:
    OUT.mkdir(exist_ok=True)
    written = []
    for filename, label, src in PAGES:
        if src is None:
            overview = (ROOT / "IDIOTS.md").read_text(encoding="utf-8")
            # The replay sits with the results it illustrates, before 4.4.
            marker = "### 4.4 The identification module"
            assert marker in overview, "IDIOTS.md changed: update the replay insertion point"
            overview = overview.replace(marker, REPLAY_FIGURE + "\n" + marker, 1)
            body, toc = render(overview)
            body = demote_headings(body)
            intro_html, _ = render(INTRO)
            blurb = REPO_BLURB.format(url=REPO_URL, short=REPO_URL.removeprefix("https://"))
            body = (
                f"<h1>{html.escape(SITE_TITLE)}</h1>\n{intro_html}\n{blurb}\n<!--TOC-->\n"
                '<p class="eyebrow" id="simple-overview">Simple overview</p>\n' + body
            )
            title = SITE_TITLE
            toc_block = toc_html(toc, 2)
        else:
            text = (ROOT / src).read_text(encoding="utf-8")
            body, toc = render(text)
            m = re.search(r"^#\s+(.+)$", text, re.M)
            title = f"{m.group(1).strip() if m else label} | nfsim"
            toc_block = toc_html(toc, 2)
        body = wrap_tables(rewrite_links(body))
        path = OUT / filename
        path.write_text(page(filename, title, body, toc_block), encoding="utf-8")
        written.append(path)
    shutil.copyfile(REPLAY_SRC, OUT / "replay.html")
    shutil.copyfile(Path(__file__).with_name("site.css"), OUT / "style.css")
    (OUT / ".nojekyll").write_text("")
    written += [OUT / "replay.html", OUT / "style.css", OUT / ".nojekyll"]
    return written


if __name__ == "__main__":
    for p in build():
        print(f"wrote {p.relative_to(ROOT)}")
