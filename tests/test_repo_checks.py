"""Tests for the repository's own verification machinery.

The checks under tools/ only earn their place if they can fail.  These
tests copy the repository into a temporary tree, break one rule at a
time and require the matching check to reject the broken tree.  A check
that cannot fail is worse than no check, because it looks like
coverage.

The copy skips the git directory and the byte-code caches, so the
checks run against the same sources that are committed.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile

# Directories that are not copied into the temporary tree.
SKIPPED_DIRECTORIES = {".git", "__pycache__", ".pytest_cache"}

# The tools under test.
DOC_CHECK = os.path.join("tools", "check_docs.py")
COUNT_CHECK = os.path.join("tools", "check_test_count.py")


def _copy_repository(destination: str) -> str:
    """Copy the repository into a temporary tree.

    Args:
        destination: Directory to copy the repository into.

    Returns:
        The path of the copied repository.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [
            name for name in subdirectories if name not in SKIPPED_DIRECTORIES
        ]
        relative = os.path.relpath(directory, root)
        target = os.path.join(destination, relative) if relative != "." else destination
        if not os.path.exists(target):
            os.makedirs(target)
        for name in names:
            if name.endswith(".pyc"):
                continue
            shutil.copy2(
                os.path.join(directory, name), os.path.join(target, name)
            )
    return destination


def _run(check: str, tree: str) -> int:
    """Run one check against a tree.

    Args:
        check: Path of the check, relative to the tree.
        tree: Root of the tree to check.

    Returns:
        The exit status of the check.
    """
    completed = subprocess.run(
        [sys.executable, os.path.join(tree, check)],
        cwd=tree,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    return completed.returncode


def _edit(path: str, old: str, new: str) -> None:
    """Replace a string in a file of the tree.

    Args:
        path: Path of the file, relative to the tree.
        old: The text to replace.
        new: The replacement text.
    """
    with io.open(path, encoding="utf-8") as handle:
        text = handle.read()
    if old not in text:
        raise AssertionError(
            "pattern {!r} is absent from {}".format(old, path)
        )
    with io.open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(old, new))


def test_doc_check_accepts_the_repository(tmp_path):
    """The document check passes on the committed tree."""
    tree = _copy_repository(str(tmp_path))
    assert _run(DOC_CHECK, tree) == 0


def test_doc_check_rejects_a_mermaid_title_that_drifted(tmp_path):
    """A Mermaid title that the figure does not declare is rejected."""
    tree = _copy_repository(str(tmp_path))
    _edit(
        os.path.join(tree, "docs", "figures", "concept_figure.md"),
        "GNNExplainer",
        "GNN Explainer",
    )
    assert _run(DOC_CHECK, tree) == 1


def test_doc_check_rejects_a_figure_referenced_by_nobody(tmp_path):
    """A figure that no document references is rejected."""
    tree = _copy_repository(str(tmp_path))
    for document in ("README.md", os.path.join("docs", "figures", "concept_figure.md")):
        _edit(
            os.path.join(tree, document),
            "02-data-collection.png",
            "02-unused.png",
        )
    assert _run(DOC_CHECK, tree) == 1


def test_doc_check_rejects_a_filled_pre_registered_cell(tmp_path):
    """A pre-registered cell that holds a result is rejected."""
    tree = _copy_repository(str(tmp_path))
    _edit(
        os.path.join(tree, "docs", "RESULTS.md"),
        "| *(pending)* | — | — | — | — |",
        "| *(pending)* | 12.4 | — | — | — |",
    )
    assert _run(DOC_CHECK, tree) == 1


def test_count_check_accepts_the_repository(tmp_path):
    """The count guard passes on the committed tree."""
    tree = _copy_repository(str(tmp_path))
    assert _run(COUNT_CHECK, tree) == 0


def test_count_check_rejects_a_wrong_count(tmp_path):
    """A document that quotes a stale test count is rejected."""
    tree = _copy_repository(str(tmp_path))
    readme = os.path.join(tree, "README.md")
    with io.open(readme, encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r"\(\d+ tests", text)
    assert match is not None, "the README no longer quotes a test count"
    # A count that cannot be right, whatever the suite holds.
    _edit(readme, match.group(0), "(9999 tests")
    assert _run(COUNT_CHECK, tree) == 1
