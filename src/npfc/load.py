from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from npfc.paths import DEFAULT_TEASER_PATH, TEASER_SHEET


PathLike = Union[str, Path]


def load_teaser(path: PathLike | None = None, *, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load the NPFC teaser spreadsheet as a single long-format table."""
    p = Path(path) if path is not None else DEFAULT_TEASER_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Teaser file not found: {p}")
    sheet = sheet_name if sheet_name is not None else TEASER_SHEET
    try:
        return pd.read_excel(p, sheet_name=sheet)
    except ValueError:
        return pd.read_excel(p, sheet_name=0)
