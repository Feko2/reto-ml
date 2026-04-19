"""Shared helpers for building and executing NPFC notebooks.

Each ``build_NN_xxx.py`` script assembles an ordered list of ``(kind, body)`` cells
(kind = ``md`` or ``code``), then passes it to :func:`build_notebook` which
writes an executed ``.ipynb`` to ``notebooks/``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import nbformat
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def build_notebook(
    filename: str,
    cells: Iterable[tuple[str, str]],
    *,
    kernel_name: str | None = None,
    timeout_s: int = 600,
) -> Path:
    """Build + execute a notebook from ``(kind, body)`` cell tuples.

    ``kind`` is ``'md'`` or ``'code'``. ``body`` is the raw source.
    The notebook is written to ``notebooks/<filename>`` with executed outputs.
    """
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": kernel_name or "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python"}

    out_cells = []
    for kind, body in cells:
        if kind == "md":
            out_cells.append(nbformat.v4.new_markdown_cell(body))
        elif kind == "code":
            out_cells.append(nbformat.v4.new_code_cell(body))
        else:
            raise ValueError(f"unknown cell kind {kind!r}")
    nb.cells = out_cells

    client = NotebookClient(nb, timeout=timeout_s, kernel_name=kernel_name or "python3")
    client.execute(cwd=str(PROJECT_ROOT))

    target = NOTEBOOKS_DIR / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, target)
    return target


if __name__ == "__main__":
    print(f"helper module; project root is {PROJECT_ROOT}", file=sys.stderr)
