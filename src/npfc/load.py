from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from npfc.paths import DEFAULT_FULL_CSV_PATH, DEFAULT_TEASER_PATH, TEASER_SHEET


PathLike = Union[str, Path]


def load_teaser(path: PathLike | None = None, *, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load the 2-subject NPFC teaser spreadsheet (kept for reproducibility)."""
    p = Path(path) if path is not None else DEFAULT_TEASER_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Teaser file not found: {p}")
    sheet = sheet_name if sheet_name is not None else TEASER_SHEET
    try:
        return pd.read_excel(p, sheet_name=sheet)
    except ValueError:
        return pd.read_excel(p, sheet_name=0)


def _coerce_timedelta(series: pd.Series) -> pd.Series:
    """Parse time strings to seconds. Handles ``HH:MM:SS`` **and** ``MM:SS``.

    The full-dataset CSV ships a mixed convention: ~12 subjects use ``HH:MM:SS``
    and the other ~29 use ``MM:SS`` for ``Test_Time``. Both decode to
    ``minutes*60 + seconds`` (or ``hours*3600 + minutes*60 + seconds``).
    Also tolerant of already-numeric inputs and NaNs.
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    s = series.astype("string")
    padded = s.where(
        ~s.str.match(r"^\d{1,2}:\d{2}$", na=False),
        "00:" + s,
    )
    td = pd.to_timedelta(padded, errors="coerce")
    return td.dt.total_seconds()


def load_full_database(
    path: PathLike | None = None,
    *,
    parse_times: bool = True,
) -> pd.DataFrame:
    """Load the full 41-subject NPFC-Test CSV as a long-format DataFrame.

    - Parses ``Timestamp`` to ``datetime``; converts ``Test_Time`` and ``Task_Time``
      from ``HH:MM:SS`` strings to float seconds (new columns keep the same names).
    - Trims whitespace from the stray trailing comma in ``Highest_Education_Level``.
    - Casts ``Task_Num`` to string to avoid 1.1/1.10 float ambiguity downstream.
    """
    p = Path(path) if path is not None else DEFAULT_FULL_CSV_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"Full database not found at {p}. Place NPFC-Test_Database_V2.csv under data/."
        )
    df = pd.read_csv(p)

    if parse_times:
        if "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=True)
        for col in ("Test_Time", "Task_Time"):
            if col in df.columns:
                df[col] = _coerce_timedelta(df[col])

    if "Task_Num" in df.columns:
        df["Task_Num"] = df["Task_Num"].astype(float).map(lambda x: f"{x:.1f}")

    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "NaN": np.nan, "": np.nan})

    if "Subject_ID" in df.columns:
        df = df.sort_values(["Subject_ID", "Test_Time"]).reset_index(drop=True)

    return df
