"""Check that the test count quoted in the documents matches the suite.

The README quotes how many tests the suite holds, and a quoted count is
a claim to verify: a suite that grows while the document keeps the old
number leaves a reader with a number that is wrong.  This check
collects the suite and compares the collected count with every count
the live documents quote.

A count inside a dated record is treated differently.  A dated record
describes what was true when it was written, so it is kept as history
and is not compared with the current suite; the exemption is printed on
every run so that it is never decorative.

Usage:
    python tools/check_test_count.py
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from typing import List, Optional, Tuple

# The repository root is derived from the location of this script, not
# from the working directory, so the check cannot be run against the
# wrong tree by accident.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A quoted test count: "38 tests", "38/38 synthetic tests pass".
COUNT_RE = re.compile(r"(?<![\d/])(\d+)(?:/(\d+))?\s+(?:synthetic\s+)?tests?\b")

# An ISO date, which marks a dated validation record.
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# The command that collects the suite.
COLLECT_COMMAND = [sys.executable, "-m", "pytest", "--collect-only", "-q"]


class CheckFailure(Exception):
    """Raised when the check cannot read its inputs."""


def _read(relative_path: str) -> str:
    """Read a file of the repository.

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


def _markdown_files() -> List[str]:
    """List the Markdown documents of the repository.

    Returns:
        The paths of the documents, relative to the repository root.
    """
    paths = []
    for directory, subdirectories, names in os.walk(ROOT):
        subdirectories[:] = [
            name
            for name in subdirectories
            if name not in (".git", "__pycache__", ".pytest_cache")
        ]
        for name in names:
            if name.endswith(".md"):
                absolute = os.path.join(directory, name)
                paths.append(os.path.relpath(absolute, ROOT))
    return sorted(paths)


def _collect_count() -> int:
    """Collect the suite and return the number of tests it holds.

    Returns:
        The number of collected tests.

    Raises:
        CheckFailure: If the suite cannot be collected, so that the
            check fails closed instead of passing on an empty count.
    """
    try:
        completed = subprocess.run(
            COLLECT_COMMAND,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
    except OSError as error:
        raise CheckFailure("pytest is not available: {}".format(error))
    if completed.returncode != 0:
        raise CheckFailure(
            "pytest could not collect the suite:\n{}".format(
                completed.stdout.strip()[-2000:]
            )
        )
    match = re.search(r"(\d+) tests? collected", completed.stdout)
    if not match:
        raise CheckFailure(
            "could not read the collected test count from:\n{}".format(
                completed.stdout.strip()[-2000:]
            )
        )
    return int(match.group(1))


def _blocks(text: str) -> List[Tuple[int, List[str]]]:
    """Split a document into blocks separated by blank lines.

    Args:
        text: The content of the document.

    Returns:
        A list of (first line number, lines of the block) pairs.
    """
    blocks: List[Tuple[int, List[str]]] = []
    current: List[str] = []
    start = 0
    for index, line in enumerate(text.splitlines()):
        if line.strip():
            if not current:
                start = index + 1
            current.append(line)
            continue
        if current:
            blocks.append((start, current))
            current = []
    if current:
        blocks.append((start, current))
    return blocks


def _claims(text: str) -> List[Tuple[int, int, Optional[str]]]:
    """Find the test counts a document quotes.

    Args:
        text: The content of the document.

    Returns:
        A list of (line number, quoted count, date of the enclosing
        record) triples.  The date is None when the claim is a live one.
    """
    blocks = _blocks(text)
    claims: List[Tuple[int, int, Optional[str]]] = []
    for position, (start_line, block) in enumerate(blocks):
        block_date = DATE_RE.search("\n".join(block))
        previous_date = None
        if position:
            previous_date = DATE_RE.search("\n".join(blocks[position - 1][1]))
        section_date = None
        for earlier in range(position - 1, -1, -1):
            lines = blocks[earlier][1]
            if lines and lines[0].lstrip().startswith("#"):
                section_date = DATE_RE.search("\n".join(lines))
                break
        date = block_date or previous_date or section_date
        for offset, line in enumerate(block):
            for match in COUNT_RE.finditer(line):
                claims.append(
                    (
                        start_line + offset,
                        int(match.group(1)),
                        date.group(0) if date else None,
                    )
                )
    return claims


def main(argv: List[str]) -> int:
    """Run the check.

    Args:
        argv: The command-line arguments, unused.

    Returns:
        0 when every live claim matches the collected count, 1 when a
        claim does not match and 2 when the check cannot run.
    """
    try:
        collected = _collect_count()
        documents = _markdown_files()
    except CheckFailure as error:
        print("check could not run: {}".format(error))
        return 2

    print("collected {} test(s)".format(collected))
    findings: List[str] = []
    for document in documents:
        text = _read(document)
        for line, quoted, date in _claims(text):
            if date is not None:
                print(
                    "exempt: {}:{} quotes {} inside a dated record ({}) and "
                    "is kept as history".format(
                        document, line, quoted, date
                    )
                )
                continue
            if quoted == collected:
                print(
                    "ok: {}:{} quotes {}".format(document, line, quoted)
                )
                continue
            findings.append(
                "{}:{} quotes {} test(s) but the suite holds {}".format(
                    document, line, quoted, collected
                )
            )

    if findings:
        for finding in findings:
            print("FAIL: {}".format(finding))
        return 1
    print("every live test count matches the suite")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
