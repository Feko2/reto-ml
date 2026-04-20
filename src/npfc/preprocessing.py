"""Phase 1 preprocessing: alignment, per-subject z-scoring, baselines, and sequence scaffolding."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from npfc.schema import (
    CANONICAL_TASK_SEQUENCE,
    COLUMN_GROUPS,
    TASK_KIND,
    task_kind_of,
    task_label_of,
)


# -----------------------------
# Canonical feature sets for the pivot (post-nb02)
# -----------------------------

EEG_BANDS = ("eeg_delta", "eeg_theta", "eeg_alpha", "eeg_beta", "eeg_gamma")
EEG_CHANNELS = ("TP9", "AF7", "AF8", "TP10")


def band_channel_matrix() -> list[str]:
    """Canonical 20-feature EEG band x channel column list.

    Order: Delta, Theta, Alpha, Beta, Gamma x TP9, AF7, AF8, TP10. This is the
    state-vector basis for the post-nb02 pivot (see plan iteration gate).
    """
    cols: list[str] = []
    for band in EEG_BANDS:
        cols.extend(COLUMN_GROUPS[band])
    return cols


def autonomic_columns() -> list[str]:
    """Autonomic block: EDA, BVP, Temperature.

    HeadBandOn and Face_Detection are deliberately excluded; they are masks, not
    state variables.
    """
    return ["EDA", "BVP", "Temperature"]


def state_vector_columns() -> list[str]:
    """20 EEG band x channel features + 3 autonomic features = 23-d state vector.

    This is the feature set every nb03-prelim analysis runs on after per-subject
    z-scoring. Facial probabilities are deliberately excluded after the 70.3%
    ResMaskNet vs SVM disagreement reported in nb02.
    """
    return band_channel_matrix() + autonomic_columns()


# -----------------------------
# Normalisation / baselines
# -----------------------------

def zscore_per_subject(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    group_col: str = "Subject_ID",
    suffix: str = "_z",
    min_std: float = 1e-6,
) -> pd.DataFrame:
    """Return df with ``{col}{suffix}`` z-scored within each subject.

    Columns with ~zero variance for a subject get NaN instead of producing a
    divide-by-zero (the matmul warning that plagued the legacy notebook).
    """
    df = df.copy()
    cols = [c for c in cols if c in df.columns]
    grouped = df.groupby(group_col, sort=False)
    means = grouped[cols].transform("mean")
    stds = grouped[cols].transform("std")
    safe_std = stds.where(stds > min_std)
    df[[f"{c}{suffix}" for c in cols]] = (df[cols] - means) / safe_std
    return df


def baseline_delta(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    baseline_task: str = "2.1",
    group_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    suffix: str = "_delta",
) -> pd.DataFrame:
    """Subtract each subject's baseline-task mean from ``cols``.

    Useful for Phenomenon 4 (cognitive load vs. meditation baseline) and Phen 6.
    """
    df = df.copy()
    cols = [c for c in cols if c in df.columns]
    baseline = (
        df.loc[df[task_col] == baseline_task]
        .groupby(group_col)[cols]
        .mean()
        .rename(columns=lambda c: f"{c}__baseline")
    )
    merged = df.merge(baseline, left_on=group_col, right_index=True, how="left")
    for c in cols:
        df[f"{c}{suffix}"] = merged[c].to_numpy() - merged[f"{c}__baseline"].to_numpy()
    return df


# -----------------------------
# Task-window extraction
# -----------------------------

def task_windows(
    df: pd.DataFrame,
    task: str,
    *,
    pad_s: float = 0.0,
    group_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
) -> pd.DataFrame:
    """Return rows belonging to ``task`` per subject, optionally padded by ``pad_s`` seconds.

    Adds ``t_in_task`` (0.0 at onset) and ``t_from_onset`` (signed seconds vs. onset).
    """
    out = []
    for sid, sub in df.groupby(group_col, sort=False):
        mask = sub[task_col] == task
        if not mask.any():
            continue
        t = sub[time_col].to_numpy()
        onset = t[mask][0]
        offset = t[mask][-1]
        window_mask = (t >= onset - pad_s) & (t <= offset + pad_s)
        slab = sub.loc[window_mask].copy()
        slab["t_from_onset"] = slab[time_col].to_numpy() - onset
        slab["t_in_task"] = np.clip(slab["t_from_onset"], 0, None)
        out.append(slab)
    if not out:
        return df.iloc[0:0].copy()
    return pd.concat(out, ignore_index=True)


# -----------------------------
# Coverage / alignment checks
# -----------------------------

def check_1hz_alignment(
    df: pd.DataFrame,
    *,
    group_col: str = "Subject_ID",
    time_col: str = "Test_Time",
    expected_step: float = 1.0,
    tol: float = 0.1,
) -> pd.DataFrame:
    """Summarise whether each subject has 1 Hz-spaced rows.

    Returns one row per subject with median/max step and fraction of steps
    within ``tol`` of ``expected_step``.
    """
    rows = []
    for sid, sub in df.groupby(group_col, sort=False):
        t = sub[time_col].to_numpy()
        if len(t) < 2:
            continue
        dt = np.diff(t)
        rows.append({
            group_col: sid,
            "n_rows": len(sub),
            "median_step_s": float(np.median(dt)),
            "max_step_s": float(np.max(dt)),
            "min_step_s": float(np.min(dt)),
            "frac_in_tol": float(np.mean(np.abs(dt - expected_step) <= tol)),
        })
    return pd.DataFrame(rows)


def head_band_mask(df: pd.DataFrame, *, col: str = "HeadBandOn") -> pd.Series:
    """Boolean mask: True where the EEG headband reports a valid contact."""
    if col not in df.columns:
        return pd.Series(True, index=df.index)
    return df[col].fillna(0).astype(int) == 1


# -----------------------------
# Sequence scaffolding (for nb06; exposed now so Phen 1/2 notebooks can reference it)
# -----------------------------

def add_sequence_columns(
    df: pd.DataFrame,
    *,
    group_col: str = "Subject_ID",
    task_col: str = "Task_Num",
) -> pd.DataFrame:
    """Attach prev/next task labels, repetition index, transition kind, and protocol position.

    - ``prev_task_num`` / ``next_task_num``: neighbouring canonical tasks.
    - ``prev_task_kind`` / ``task_kind``: coarse kind (from :data:`TASK_KIND`).
    - ``position_in_protocol``: 0..21 index into the canonical sequence.
    - ``task_repetition_index``: nth occurrence of a given kind for this subject
      (1-indexed), only populated for kinds that repeat (writing, meditation,
      concentration_video).
    - ``transition_kind``: ``'first'`` (no prior task), ``'same_type'`` (same kind
      as previous), or ``'different_type'``.
    """
    df = df.copy()

    protocol_pos = {t: i for i, t in enumerate(CANONICAL_TASK_SEQUENCE)}
    df["position_in_protocol"] = df[task_col].map(protocol_pos).astype("Int64")
    df["task_kind"] = df[task_col].map(TASK_KIND).fillna("other")

    prev_task_num: list[str | None] = []
    next_task_num: list[str | None] = []
    prev_task_kind: list[str | None] = []
    repetition: list[int | None] = []
    transition_kind: list[str | None] = []

    for _, sub in df.groupby(group_col, sort=False):
        task_order = sub[task_col].drop_duplicates().tolist()
        kind_order = [task_kind_of(t) for t in task_order]
        idx_map = {t: i for i, t in enumerate(task_order)}

        kind_rep_counter: dict[str, int] = {}
        task_rep_index: dict[str, int] = {}
        for t, k in zip(task_order, kind_order):
            kind_rep_counter.setdefault(k, 0)
            kind_rep_counter[k] += 1
            task_rep_index[t] = kind_rep_counter[k]

        for t in sub[task_col].to_numpy():
            i = idx_map.get(t)
            if i is None:
                prev_task_num.append(None); next_task_num.append(None)
                prev_task_kind.append(None); repetition.append(None)
                transition_kind.append(None); continue
            pt = task_order[i - 1] if i > 0 else None
            nt = task_order[i + 1] if i < len(task_order) - 1 else None
            pk = task_kind_of(pt) if pt else None
            ck = task_kind_of(t)
            prev_task_num.append(pt); next_task_num.append(nt)
            prev_task_kind.append(pk)
            repetition.append(task_rep_index.get(t))
            if pt is None:
                transition_kind.append("first")
            elif pk == ck:
                transition_kind.append("same_type")
            else:
                transition_kind.append("different_type")

    df["prev_task_num"] = prev_task_num
    df["next_task_num"] = next_task_num
    df["prev_task_kind"] = prev_task_kind
    df["task_repetition_index"] = pd.array(repetition, dtype="Int64")
    df["transition_kind"] = transition_kind
    df["task_label"] = df[task_col].map(task_label_of)
    return df
