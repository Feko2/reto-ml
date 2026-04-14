from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from npfc.paths import default_teaser_path
from npfc.schema import COLUMN_GROUPS

SHEET_NAME = "npfc_alldata_teaser"


def load_teaser(
    path: str | Path | None = None,
    *,
    parse_subject_metadata: bool = True,
    **read_excel_kw: Any,
) -> pd.DataFrame:
    """
    Load the NPFC teaser sheet as a DataFrame.

    Demographic columns are repeated on every row; if ``parse_subject_metadata`` is True,
    they are copied from the first row per ``Subject_ID`` so within-subject rows stay consistent.
    """
    path = Path(path) if path is not None else default_teaser_path()
    df = pd.read_excel(path, sheet_name=SHEET_NAME, **read_excel_kw)
    if parse_subject_metadata and "Subject_ID" in df.columns:
        demo = COLUMN_GROUPS["demographics"]
        present = [c for c in demo if c in df.columns]
        if present:

            def _first_non_na(s: pd.Series):
                return s.dropna().iloc[0] if s.notna().any() else pd.NA

            meta = df.groupby("Subject_ID", sort=False)[present].agg(_first_non_na)
            df = df.drop(columns=present, errors="ignore")
            df = df.merge(meta, on="Subject_ID", how="left")
    return df


def subject_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """One row per ``Subject_ID`` for questionnaire / static fields."""
    cols = ["Subject_ID"] + [c for c in COLUMN_GROUPS["demographics"] if c in df.columns]
    if len(cols) <= 1:
        return df[["Subject_ID"]].drop_duplicates()
    return df[cols].drop_duplicates(subset=["Subject_ID"]).reset_index(drop=True)
