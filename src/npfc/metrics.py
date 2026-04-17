"""Cross-modal and per-subject metrics for the phenomenon notebooks.

The sequence-dynamics metrics (state distance at boundary, adaptation curve,
change-point alignment, etc.) are deliberately deferred to a follow-up commit
once Phenomena 1 and 2 are reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from npfc.schema import EMOTION_CLASSES


# -----------------------------
# Phenomenon 1 — temporal asynchrony
# -----------------------------

@dataclass
class LagProfile:
    """Lag profile for one (subject, pair) cross-correlation."""

    lags: np.ndarray
    values: np.ndarray
    subject_id: str
    x_col: str
    y_col: str

    @property
    def argmax_lag(self) -> float:
        """Lag (seconds) at which the correlation is maximised. NaN if empty."""
        if self.values.size == 0 or np.all(np.isnan(self.values)):
            return float("nan")
        return float(self.lags[int(np.nanargmax(self.values))])

    @property
    def peak_corr(self) -> float:
        if self.values.size == 0 or np.all(np.isnan(self.values)):
            return float("nan")
        return float(np.nanmax(self.values))


def lagged_xcorr(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_lag: int = 10,
    step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Pearson cross-correlation between ``x`` and ``y`` over lags in samples.

    Positive lag ⇒ ``y`` lags ``x`` (i.e. we correlate x[t] with y[t+lag]).
    Both arrays must be 1-D and equal length. NaNs are handled pairwise.

    Returns ``(lags, values)`` with length ``2*max_lag // step + 1``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")

    lags = np.arange(-max_lag, max_lag + 1, step, dtype=int)
    values = np.full(lags.shape, np.nan, dtype=float)
    n = len(x)
    for i, lag in enumerate(lags):
        if lag >= 0:
            xs, ys = x[: n - lag], y[lag:]
        else:
            xs, ys = x[-lag:], y[: n + lag]
        m = ~(np.isnan(xs) | np.isnan(ys))
        if m.sum() < 10:
            continue
        xs, ys = xs[m], ys[m]
        if xs.std() < 1e-9 or ys.std() < 1e-9:
            continue
        values[i] = float(np.corrcoef(xs, ys)[0, 1])
    return lags, values


def lag_profiles_per_subject(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    group_col: str = "Subject_ID",
    max_lag: int = 10,
) -> list[LagProfile]:
    """Compute per-subject lagged cross-correlation profiles for ``x_col`` vs ``y_col``."""
    out: list[LagProfile] = []
    for sid, sub in df.groupby(group_col, sort=False):
        x = sub[x_col].to_numpy(dtype=float)
        y = sub[y_col].to_numpy(dtype=float)
        lags, vals = lagged_xcorr(x, y, max_lag=max_lag)
        out.append(LagProfile(lags=lags, values=vals, subject_id=str(sid), x_col=x_col, y_col=y_col))
    return out


def summarise_lag_profiles(profiles: Iterable[LagProfile]) -> pd.DataFrame:
    """One row per subject with peak lag / peak correlation."""
    return pd.DataFrame(
        [
            {
                "Subject_ID": p.subject_id,
                "x_col": p.x_col,
                "y_col": p.y_col,
                "argmax_lag_s": p.argmax_lag,
                "peak_corr": p.peak_corr,
            }
            for p in profiles
        ]
    )


# -----------------------------
# Phenomenon 2 — algorithm disagreement
# -----------------------------

def _argmax_emotion(df: pd.DataFrame, prefix: str, classes: Iterable[str] = EMOTION_CLASSES) -> pd.Series:
    cols = [f"{prefix}_{c}" for c in classes if f"{prefix}_{c}" in df.columns]
    if not cols:
        raise KeyError(f"No columns with prefix {prefix!r} found")
    arr = df[cols].to_numpy()
    all_nan = np.all(np.isnan(arr), axis=1)
    idx = np.where(all_nan, -1, np.nanargmax(arr, axis=1))
    labels = np.array([c.removeprefix(f"{prefix}_") for c in cols])
    out = np.where(idx >= 0, labels[idx.clip(min=0)], None)
    return pd.Series(out, index=df.index, dtype="object")


def dominant_emotion(
    df: pd.DataFrame,
    *,
    source: str = "resmasknet",
    classes: Iterable[str] = EMOTION_CLASSES,
) -> pd.Series:
    """Return the dominant emotion label per row for ``resmasknet`` or ``svm``."""
    return _argmax_emotion(df, prefix=source, classes=classes)


def agreement_matrix(
    df: pd.DataFrame,
    *,
    face_detection_col: str = "Face_Detection",
    classes: Iterable[str] = EMOTION_CLASSES,
) -> pd.DataFrame:
    """Confusion matrix: rows ResMaskNet argmax, columns SVM argmax.

    Rows with ``face_detection_col != 1`` are dropped before counting.
    """
    use = df
    if face_detection_col in df.columns:
        use = df.loc[df[face_detection_col] == 1]
    rm = dominant_emotion(use, source="resmasknet", classes=classes)
    sv = dominant_emotion(use, source="svm", classes=classes)
    mask = rm.notna() & sv.notna()
    cm = pd.crosstab(rm[mask], sv[mask], dropna=False)
    ordered = [c for c in classes if c in cm.index or c in cm.columns]
    cm = cm.reindex(index=ordered, columns=ordered, fill_value=0)
    return cm


def ambiguity_index(
    df: pd.DataFrame,
    *,
    group_col: str = "Subject_ID",
    face_detection_col: str = "Face_Detection",
    classes: Iterable[str] = EMOTION_CLASSES,
) -> pd.DataFrame:
    """Per-subject fraction of frames where ResMaskNet and SVM disagree on argmax.

    Only frames with ``face_detection_col == 1`` are counted.
    """
    use = df
    if face_detection_col in df.columns:
        use = df.loc[df[face_detection_col] == 1].copy()
    use["__rm"] = dominant_emotion(use, source="resmasknet", classes=classes)
    use["__sv"] = dominant_emotion(use, source="svm", classes=classes)
    use = use.dropna(subset=["__rm", "__sv"])
    use["__disagree"] = (use["__rm"] != use["__sv"]).astype(int)
    out = (
        use.groupby(group_col)
        .agg(n_frames=("__disagree", "size"), n_disagree=("__disagree", "sum"))
        .reset_index()
    )
    out["ambiguity_index"] = out["n_disagree"] / out["n_frames"].where(out["n_frames"] > 0)
    return out


def task_ambiguity(
    df: pd.DataFrame,
    *,
    task_col: str = "Task_Num",
    face_detection_col: str = "Face_Detection",
    classes: Iterable[str] = EMOTION_CLASSES,
) -> pd.DataFrame:
    """Fraction of algorithm disagreement aggregated by task (pooled across subjects)."""
    use = df
    if face_detection_col in df.columns:
        use = df.loc[df[face_detection_col] == 1].copy()
    use["__rm"] = dominant_emotion(use, source="resmasknet", classes=classes)
    use["__sv"] = dominant_emotion(use, source="svm", classes=classes)
    use = use.dropna(subset=["__rm", "__sv"])
    use["__disagree"] = (use["__rm"] != use["__sv"]).astype(int)
    out = (
        use.groupby(task_col)
        .agg(n_frames=("__disagree", "size"), n_disagree=("__disagree", "sum"))
        .reset_index()
    )
    out["ambiguity_index"] = out["n_disagree"] / out["n_frames"].where(out["n_frames"] > 0)
    return out


# -----------------------------
# Phenomenon 3 — expressive suppression (facial vs. autoreport)
# -----------------------------

def dissociation_index(
    df: pd.DataFrame,
    *,
    group_col: str = "Subject_ID",
    valence_col: str = "Selfreport_valence",
    happy_col: str = "resmasknet_happiness",
    sad_col: str = "resmasknet_sadness",
    face_detection_col: str = "Face_Detection",
    min_obs: int = 30,
) -> pd.DataFrame:
    """Per-subject dissociation between self-reported valence and facial valence.

    Facial valence is defined as ``happy - sad``. Returns ``1 - |corr|``; values
    near 1 indicate strong dissociation (possible expressive suppression).
    """
    cols = [valence_col, happy_col, sad_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for dissociation_index: {missing}")

    use = df.copy()
    use["__facial_valence"] = use[happy_col] - use[sad_col]
    if face_detection_col in use.columns:
        use = use.loc[use[face_detection_col] == 1]
    use = use.dropna(subset=[valence_col, "__facial_valence"])

    rows = []
    for sid, sub in use.groupby(group_col, sort=False):
        if len(sub) < min_obs or sub[valence_col].std() < 1e-9 or sub["__facial_valence"].std() < 1e-9:
            rho = np.nan
        else:
            rho = float(np.corrcoef(sub[valence_col], sub["__facial_valence"])[0, 1])
        rows.append({
            "Subject_ID": sid,
            "n_obs": len(sub),
            "corr_valence_facial": rho,
            "dissociation_index": (1 - abs(rho)) if np.isfinite(rho) else np.nan,
        })
    return pd.DataFrame(rows)


def neutrality_ratio(
    df: pd.DataFrame,
    *,
    task_filter: Iterable[str] | None = None,
    group_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    face_detection_col: str = "Face_Detection",
) -> pd.DataFrame:
    """Per-subject fraction of detected-face frames whose dominant ResMaskNet label is 'neutral'.

    ``task_filter`` restricts to the listed Task_Num codes (e.g. ``{'6.1'}`` for
    the emotional video).
    """
    use = df
    if face_detection_col in use.columns:
        use = use.loc[use[face_detection_col] == 1]
    if task_filter is not None:
        use = use.loc[use[task_col].isin(set(task_filter))]
    use = use.assign(__rm=dominant_emotion(use, source="resmasknet")).dropna(subset=["__rm"])
    use["__neutral"] = (use["__rm"] == "neutral").astype(int)
    out = (
        use.groupby(group_col)
        .agg(n_frames=("__neutral", "size"), n_neutral=("__neutral", "sum"))
        .reset_index()
    )
    out["neutrality_ratio"] = out["n_neutral"] / out["n_frames"].where(out["n_frames"] > 0)
    return out
