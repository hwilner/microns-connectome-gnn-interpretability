"""Check that the documents, the figures and the pre-registration agree.

The repository carries a concept figure, a Mermaid source for it and a
pre-registered results package.  Nothing connected them: the Mermaid
source described a different diagram than the committed raster, one
figure was referenced by no document, the README captioned a concept
figure as "Figure 1" although the pre-registration owns that number,
and the pre-registered tables could have been filled with results
without anything noticing.

This check makes those agreements enforceable:

1. Every file under docs/figures/ is referenced by a tracked document.
2. The Mermaid source and the rendered figure declare the same box
   titles, so the two describe one diagram.
3. The committed figure is byte-identical to a fresh render of its
   source, so the figure cannot drift from the code that draws it.
4. Only the pre-registration captions figures by number.
5. The pre-registered tables still hold placeholders, so no empirical
   cell can be filled in silently.

Usage:
    python tools/check_docs.py
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from typing import Dict, List, Tuple

# The repository root is derived from the location of this script, not
# from the working directory, so the check cannot be run against the
# wrong tree by accident.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The document that owns the pre-registered table and figure numbers.
PREREGISTRATION = "docs/RESULTS.md"

# The document that holds the Mermaid source of the concept figure.
MERMAID_SOURCE = "docs/figures/concept_figure.md"

# The rendered concept figure and the script that draws it.
CONCEPT_FIGURE = "docs/figures/01-concept-schematic.svg"
CONCEPT_RENDERER = "tools/make_concept_figure.py"

# A figure caption: a line that starts with a figure number.  The
# pre-registration is the only document allowed to use one.
CAPTION_RE = re.compile(r"(?m)^[ \t>*]*Figure[ \t]+(\d+)\b")

# The placeholders a pre-registered table cell may hold.
PLACEHOLDERS = ("", "—", "*(pending)*", "*pending*")

# A node definition of the Mermaid source: an identifier and a label.
NODE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[(.*?)\]")

# A box title of the rendered figure.
BOX_TITLE_RE = re.compile(r'class="box-title">([^<]*)<')


class CheckFailure(Exception):
    """Raised when the documents and the repository disagree."""


def _read(relative_path: str) -> str:
    """Read a tracked file.

    Args:
        relative_path: Path of the file, relative to the repository root.

    Returns:
        The content of the file.

    Raises:
        CheckFailure: If the file cannot be read.
    """
    absolute = os.path.join(ROOT, relative_path)
    if not os.path.exists(absolute):
        raise CheckFailure("missing file: {}".format(relative_path))
    with io.open(absolute, encoding="utf-8") as handle:
        return handle.read()


def _tracked_files() -> List[str]:
    """List the files tracked by git.

    Returns:
        The tracked paths, relative to the repository root.

    Raises:
        CheckFailure: If git cannot list them, so that the check fails
            closed instead of passing on an empty file list.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", ROOT, "ls-files"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
    except OSError:
        completed = None
    if completed is not None and completed.returncode == 0:
        return [
            line for line in completed.stdout.splitlines() if line.strip()
        ]
    # git is unavailable, which happens when the repository is checked
    # out as a plain tree; the working tree is then the file list.
    return _walk_tree()


def _walk_tree() -> List[str]:
    """List the files of the working tree.

    Returns:
        The paths of the files, relative to the repository root.
    """
    paths: List[str] = []
    for directory, subdirectories, names in os.walk(ROOT):
        subdirectories[:] = [
            name
            for name in subdirectories
            if name not in (".git", "__pycache__", ".pytest_cache")
        ]
        for name in names:
            if name.endswith(".pyc"):
                continue
            absolute = os.path.join(directory, name)
            paths.append(os.path.relpath(absolute, ROOT))
    return sorted(paths)


def _mermaid_titles(text: str) -> List[str]:
    """Extract the node titles of the Mermaid source.

    Args:
        text: The content of the Mermaid source document.

    Returns:
        The node titles, in the order they are declared.
    """
    blocks = re.findall(r"(?s)```mermaid\n(.*?)```", text)
    if not blocks:
        raise CheckFailure(
            "{} holds no mermaid block".format(MERMAID_SOURCE)
        )
    titles: List[str] = []
    for label in NODE_RE.findall(blocks[0]):
        title = label.split("<br/>")[0]
        title = title.replace('"', "").replace("'", "").strip()
        if title and title not in titles:
            titles.append(title)
    return titles


def _svg_titles(text: str) -> List[str]:
    """Extract the box titles of the rendered figure.

    Args:
        text: The content of the SVG figure.

    Returns:
        The box titles, in the order they are drawn.
    """
    return [title.strip() for title in BOX_TITLE_RE.findall(text)]


def _check_figure_references(tracked: List[str]) -> List[str]:
    """Check that every figure file is referenced by a document.

    Args:
        tracked: The tracked paths of the repository.

    Returns:
        A list of findings; empty when the check passes.
    """
    findings: List[str] = []
    documents = {
        path: _read(path)
        for path in tracked
        if path.endswith(".md")
    }
    for path in sorted(tracked):
        if not path.startswith("docs/figures/"):
            continue
        name = os.path.basename(path)
        if not any(name in text for text in documents.values()):
            findings.append(
                "{} is referenced by no document".format(path)
            )
    return findings


def _check_mermaid_matches_figure() -> List[str]:
    """Check that the Mermaid source and the figure declare one diagram.

    Returns:
        A list of findings; empty when the check passes.
    """
    mermaid = _mermaid_titles(_read(MERMAID_SOURCE))
    svg = _svg_titles(_read(CONCEPT_FIGURE))
    findings: List[str] = []
    for title in mermaid:
        if title not in svg:
            findings.append(
                "the Mermaid source declares {!r}, which the rendered "
                "figure does not".format(title)
            )
    for title in svg:
        if title not in mermaid:
            findings.append(
                "the rendered figure declares {!r}, which the Mermaid "
                "source does not".format(title)
            )
    return findings


def _check_figure_is_current() -> List[str]:
    """Check that the committed figure matches a fresh render.

    Returns:
        A list of findings; empty when the check passes.
    """
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import make_concept_figure
    except ImportError as error:
        raise CheckFailure(
            "cannot import the figure renderer: {}".format(error)
        )
    rendered = make_concept_figure.render_svg()
    committed = _read(CONCEPT_FIGURE)
    if rendered != committed:
        return [
            "{} differs from a fresh render; run python tools/"
            "make_concept_figure.py".format(CONCEPT_FIGURE)
        ]
    return []


def _check_figure_numbers(tracked: List[str]) -> List[str]:
    """Check that only the pre-registration captions figures by number.

    Args:
        tracked: The tracked paths of the repository.

    Returns:
        A list of findings; empty when the check passes.
    """
    findings: List[str] = []
    for path in tracked:
        if not path.endswith(".md") or path == PREREGISTRATION:
            continue
        text = _read(path)
        for match in CAPTION_RE.finditer(text):
            line = text[: match.start()].count("\n") + 1
            findings.append(
                "{}:{} captions 'Figure {}'; the figure numbers are "
                "pre-registered in {}".format(
                    path, line, match.group(1), PREREGISTRATION
                )
            )
    return findings


def _preregistered_rows(text: str) -> List[List[str]]:
    """Return the data rows of the pre-registered tables.

    Args:
        text: The content of the pre-registration document.

    Returns:
        The cells of every data row of the pre-registered tables.

    Raises:
        CheckFailure: If the pre-registered section cannot be located.
    """
    start = text.find("## Pre-registered tables")
    if start < 0:
        raise CheckFailure(
            "{} has no 'Pre-registered tables' section".format(PREREGISTRATION)
        )
    end = text.find("\n## ", start + 1)
    section = text[start:] if end < 0 else text[start:end]
    rows: List[List[str]] = []
    block: List[str] = []
    for line in section.splitlines():
        if line.strip().startswith("|"):
            block.append(line)
            continue
        if block:
            rows.extend(_table_data_rows(block))
            block = []
    if block:
        rows.extend(_table_data_rows(block))
    return rows


def _table_data_rows(block: List[str]) -> List[List[str]]:
    """Split a Markdown table into its data rows.

    The header row and the separator row carry no data, so they are
    dropped; every other row is returned cell by cell.

    Args:
        block: The lines of one Markdown table.

    Returns:
        The cells of the data rows.
    """
    cells = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in block
    ]
    separator = re.compile(r"^:?-{2,}:?$")
    if len(cells) > 1 and all(
        separator.match(cell) for cell in cells[1] if cell
    ):
        return cells[2:]
    return cells[1:]


def _check_preregistration_is_empty() -> List[str]:
    """Check that the pre-registered tables still hold placeholders.

    Returns:
        A list of findings; empty when the check passes.
    """
    findings: List[str] = []
    for index, row in enumerate(_preregistered_rows(_read(PREREGISTRATION))):
        for cell in row:
            if cell not in PLACEHOLDERS:
                findings.append(
                    "{}: the pre-registered table {} holds {!r}; a "
                    "pre-registered cell may only hold a placeholder"
                    .format(PREREGISTRATION, index + 1, cell)
                )
    return findings


def main(argv: List[str]) -> int:
    """Run the checks.

    Args:
        argv: The command-line arguments, unused.

    Returns:
        0 when every check passes, 1 when a check fails and 2 when the
        checks cannot read their inputs.
    """
    try:
        tracked = _tracked_files()
        findings: List[str] = []
        findings.extend(_check_figure_references(tracked))
        findings.extend(_check_mermaid_matches_figure())
        findings.extend(_check_figure_is_current())
        findings.extend(_check_figure_numbers(tracked))
        findings.extend(_check_preregistration_is_empty())
    except CheckFailure as error:
        print("check could not run: {}".format(error))
        return 2

    if findings:
        for finding in findings:
            print("FAIL: {}".format(finding))
        print("{} finding(s)".format(len(findings)))
        return 1
    print("documents, figures and pre-registration agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
