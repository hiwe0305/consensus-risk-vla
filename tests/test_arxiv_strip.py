"""arXiv source preparation (paper/autonomous-robotics/arxiv_strip.py): comments out, typesetting unchanged."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "autonomous-robotics"))
# The manuscript (paper/) is kept out of the public repository: skip when it is absent.
ax = pytest.importorskip("arxiv_strip")


def test_comment_only_lines_are_dropped():
    assert ax.strip_comments("a\n%% note\n  % indented note\nb\n") == "a\nb\n"


def test_trailing_comment_keeps_the_percent_sign():
    # the % that ends a line suppresses the end-of-line space: it must stay, only the text after it goes
    assert ax.strip_comments("\\usepackage{xr}% cross-references\n") == "\\usepackage{xr}%\n"


def test_escaped_percent_is_text_not_a_comment():
    assert ax.strip_comments("from 24.3\\% to 36.6\\% % gain\n") == "from 24.3\\% to 36.6\\% %\n"


def test_backslash_pair_before_percent_starts_a_comment():
    # \\ is a line break, so the % after it opens a comment
    assert ax.strip_comments("row \\\\% end of row\n") == "row \\\\%\n"


def test_blank_lines_are_kept():
    assert ax.strip_comments("a\n\nb\n") == "a\n\nb\n"


def test_pdfoutput_goes_first():
    out = ax.prepare_main("%% header\n\\documentclass{sn-jnl}\n")
    assert out.splitlines()[0] == "\\pdfoutput=1" and "\\documentclass{sn-jnl}" in out and "header" not in out
