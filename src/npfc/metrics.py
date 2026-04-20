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


# -----------------------------
# Preliminary transition cost (nb03-prelim) — central RQ from intro doc
# -----------------------------
#
# These metrics treat the per-subject z-scored state vector as the unit of
# analysis. They deliberately do not consume facial probabilities; after the
# 70.3% ResMaskNet vs SVM disagreement in nb02, facial labels are no longer
# trusted as a downstream dependent variable.

def band_activation_by_task(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    group_col: str = "task_kind",
    subject_col: str = "Subject_ID",
    headband_col: str = "HeadBandOn",
) -> pd.DataFrame:
    """Cohort-mean z-score of each feature aggregated by task kind.

    Two-step aggregation: per-subject mean within each ``group_col`` value, then
    cohort mean across subjects. This avoids letting subjects with longer task
    windows dominate the pooled mean.

    Parameters
    ----------
    df
        Long-format frame containing ``features``, ``group_col``, ``subject_col``.
        Features should already be per-subject z-scored.
    features
        Column list (typically the 20 EEG band x channel features plus EDA/BVP/Temperature).
    group_col
        Aggregation key (default ``task_kind`` from ``add_sequence_columns``).
    headband_col
        If present, EEG rows with ``headband_col != 1`` are dropped before the
        mean. Autonomic-only features are still computed on all rows; this
        function does not separate them, so callers that care about non-EEG
        features should also pass them in a separate call without the mask.
    """
    use = df
    if headband_col in df.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    feats = [c for c in features if c in use.columns]
    per_subject = use.groupby([subject_col, group_col])[feats].mean()
    cohort = per_subject.groupby(group_col).mean()
    return cohort


def _window_mean(arr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if mask.sum() < 2:
        return None
    return np.nanmean(arr[mask], axis=0)


def state_distance_at_boundary(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
    pre_s: float = 10.0,
    post_s: float = 10.0,
    transition_col: str | None = "transition_kind",
    headband_col: str | None = "HeadBandOn",
) -> pd.DataFrame:
    """Per-subject, per-canonical-boundary L2 distance between the pre/post state vectors.

    For each (subject, boundary) pair, take the mean of ``features`` over the
    ``pre_s`` seconds preceding the boundary and over the ``post_s`` seconds
    following it, then compute the Euclidean distance between the two means.

    Returns one row per (subject, boundary) with columns:
    ``Subject_ID``, ``boundary_idx``, ``prev_task``, ``next_task``,
    ``transition_kind`` (if present), ``n_pre``, ``n_post``, ``distance``.
    """
    feats = [c for c in features if c in df.columns]
    if not feats:
        raise ValueError("No requested features found in df")

    use = df
    if headband_col and headband_col in df.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    use = use.sort_values([subject_col, time_col])

    rows: list[dict] = []
    for sid, sub in use.groupby(subject_col, sort=False):
        sub = sub.reset_index(drop=True)
        t = sub[time_col].to_numpy(dtype=float)
        tasks = sub[task_col].to_numpy()
        arr = sub[feats].to_numpy(dtype=float)
        change_mask = np.zeros(len(sub), dtype=bool)
        change_mask[1:] = tasks[1:] != tasks[:-1]
        boundary_indices = np.where(change_mask)[0]
        for b_idx, i in enumerate(boundary_indices):
            t0 = t[i]
            pre_mask = (t >= t0 - pre_s) & (t < t0)
            post_mask = (t >= t0) & (t < t0 + post_s)
            pre_mean = _window_mean(arr, pre_mask)
            post_mean = _window_mean(arr, post_mask)
            if pre_mean is None or post_mean is None:
                continue
            valid = ~(np.isnan(pre_mean) | np.isnan(post_mean))
            if valid.sum() < max(2, len(feats) // 4):
                continue
            d = float(np.sqrt(np.nansum((pre_mean[valid] - post_mean[valid]) ** 2)))
            row: dict = {
                subject_col: sid,
                "boundary_idx": b_idx,
                "prev_task": tasks[i - 1] if i > 0 else None,
                "next_task": tasks[i],
                "n_pre": int(pre_mask.sum()),
                "n_post": int(post_mask.sum()),
                "distance": d,
            }
            if transition_col and transition_col in sub.columns:
                row[transition_col] = sub[transition_col].iloc[i]
            rows.append(row)
    return pd.DataFrame(rows)


def within_task_null_distances(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
    pre_s: float = 10.0,
    post_s: float = 10.0,
    n_shuffles_per_task: int = 30,
    rng_seed: int = 42,
    headband_col: str | None = "HeadBandOn",
) -> pd.DataFrame:
    """Null distribution: random within-task pre/post pairs, same window sizes.

    For each (subject, task) with at least ``pre_s + post_s`` seconds of data,
    sample ``n_shuffles_per_task`` random anchor times whose window pair fits
    inside the task, then compute the same L2 distance as
    :func:`state_distance_at_boundary`.

    Returns one row per shuffle with the same ``distance`` column.
    """
    feats = [c for c in features if c in df.columns]
    if not feats:
        raise ValueError("No requested features found in df")

    use = df
    if headband_col and headband_col in df.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    use = use.sort_values([subject_col, time_col])
    rng = np.random.default_rng(rng_seed)

    rows: list[dict] = []
    min_span = pre_s + post_s
    for (sid, task), sub in use.groupby([subject_col, task_col], sort=False):
        sub = sub.reset_index(drop=True)
        t = sub[time_col].to_numpy(dtype=float)
        if len(t) < 4:
            continue
        t0_min, t0_max = t[0] + pre_s, t[-1] - post_s
        if t0_max - t0_min < 1.0 or (t[-1] - t[0]) < min_span:
            continue
        arr = sub[feats].to_numpy(dtype=float)
        anchors = rng.uniform(t0_min, t0_max, size=n_shuffles_per_task)
        for a in anchors:
            pre_mask = (t >= a - pre_s) & (t < a)
            post_mask = (t >= a) & (t < a + post_s)
            pre_mean = _window_mean(arr, pre_mask)
            post_mean = _window_mean(arr, post_mask)
            if pre_mean is None or post_mean is None:
                continue
            valid = ~(np.isnan(pre_mean) | np.isnan(post_mean))
            if valid.sum() < max(2, len(feats) // 4):
                continue
            d = float(np.sqrt(np.nansum((pre_mean[valid] - post_mean[valid]) ** 2)))
            rows.append({
                subject_col: sid,
                task_col: task,
                "anchor_time": float(a),
                "distance": d,
            })
    return pd.DataFrame(rows)


# -----------------------------
# Phenomena 4 / 5 / 6 — shared aggregation helpers
# -----------------------------
#
# These three phenomena all need the same building block: per-subject mean of a
# state-vector feature inside a specific task window, optionally expressed as a
# delta from a baseline task. Centralising the aggregation here keeps the three
# notebooks comparable (same headband mask, same baseline convention).

def task_means_per_subject(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    task_filter: Iterable[str] | None = None,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    headband_col: str | None = "HeadBandOn",
) -> pd.DataFrame:
    """Per-subject, per-task mean of ``features``.

    Returns long-format frame with columns ``Subject_ID``, ``Task_Num``,
    ``n_obs``, then one column per feature. EEG features are masked to
    ``HeadBandOn == 1`` rows when ``headband_col`` is present; autonomic-only
    callers can pass ``headband_col=None`` to keep all rows.
    """
    feats = [c for c in features if c in df.columns]
    if not feats:
        raise ValueError("No requested features found in df")
    use = df
    if headband_col and headband_col in df.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    if task_filter is not None:
        use = use.loc[use[task_col].isin(set(task_filter))]
    grouped = use.groupby([subject_col, task_col], sort=False)
    out = grouped[feats].mean().reset_index()
    out.insert(2, "n_obs", grouped.size().reset_index(drop=True).to_numpy())
    return out


def baseline_delta_means(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    task: str,
    baseline_task: str,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    headband_col: str | None = "HeadBandOn",
) -> pd.DataFrame:
    """Per-subject (task mean - baseline mean) for each feature.

    The output is the natural unit for "cognitive delta" (Phenomenon 4) or
    "writing-task delta" (Phenomenon 5): for each subject, how far does the
    feature mean during ``task`` move relative to the same subject's mean during
    ``baseline_task``? Returns one row per subject with columns
    ``Subject_ID``, ``n_task``, ``n_baseline`` and one ``{feature}__delta``
    column per feature.
    """
    feats = [c for c in features if c in df.columns]
    if not feats:
        raise ValueError("No requested features found in df")
    means = task_means_per_subject(
        df, feats,
        task_filter=[task, baseline_task],
        subject_col=subject_col,
        task_col=task_col,
        headband_col=headband_col,
    )
    pivot_means = means.pivot(index=subject_col, columns=task_col, values=feats)
    if isinstance(pivot_means.columns, pd.MultiIndex):
        pivot_n = means.pivot(index=subject_col, columns=task_col, values="n_obs")
    else:
        raise RuntimeError("Unexpected pivot shape; expected MultiIndex columns")
    out = pd.DataFrame(index=pivot_means.index)
    for f in feats:
        if (f, task) in pivot_means.columns and (f, baseline_task) in pivot_means.columns:
            out[f"{f}__delta"] = pivot_means[(f, task)] - pivot_means[(f, baseline_task)]
        else:
            out[f"{f}__delta"] = np.nan
    out["n_task"] = pivot_n[task] if task in pivot_n.columns else np.nan
    out["n_baseline"] = pivot_n[baseline_task] if baseline_task in pivot_n.columns else np.nan
    return out.reset_index()


def within_task_stability_slope(
    df: pd.DataFrame,
    feature: str,
    *,
    task: str,
    window_s: float = 10.0,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
    headband_col: str | None = "HeadBandOn",
    min_points: int = 20,
) -> pd.DataFrame:
    """Per-subject slope of rolling-standard-deviation vs time-in-task.

    A negative slope means the signal is *stabilising* over the task (variance
    shrinks); a positive slope means it is *destabilising*. This is the
    operationalisation we use in Phenomenon 4 to ask whether subjects whose
    physiology stabilises during the math task self-report higher focus.

    Returns one row per subject with ``slope`` (1/s units of the rolling std)
    and ``n_points``.
    """
    if feature not in df.columns:
        raise KeyError(feature)
    use = df.loc[df[task_col] == task].copy()
    if headband_col and headband_col in use.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    use = use.sort_values([subject_col, time_col])

    rows: list[dict] = []
    for sid, sub in use.groupby(subject_col, sort=False):
        t = sub[time_col].to_numpy(dtype=float)
        x = sub[feature].to_numpy(dtype=float)
        if len(x) < min_points:
            rows.append({subject_col: sid, "slope": np.nan, "n_points": len(x)})
            continue
        t = t - t[0]
        ser = pd.Series(x).rolling(int(window_s), min_periods=max(3, int(window_s) // 2)).std()
        m = ser.notna() & np.isfinite(t)
        if m.sum() < min_points:
            rows.append({subject_col: sid, "slope": np.nan, "n_points": int(m.sum())})
            continue
        slope = float(np.polyfit(t[m], ser[m].to_numpy(), 1)[0])
        rows.append({subject_col: sid, "slope": slope, "n_points": int(m.sum())})
    return pd.DataFrame(rows)


def lag1_autocorr_per_subject(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    subject_col: str = "Subject_ID",
    time_col: str = "Test_Time",
    headband_col: str | None = "HeadBandOn",
    min_obs: int = 60,
) -> pd.DataFrame:
    """Per-subject, per-feature lag-1 (AR(1)) autocorrelation.

    Operationalises emotional inertia (Kuppens, Allen & Sheeber 2010) at the
    1-Hz physiological scale used in NPFC-Test. Per Gap 2 of the intro doc:
    inertia is well-documented in clinical questionnaire data but rarely
    measured second-by-second on physiology.

    Returns long-format frame with columns ``Subject_ID``, ``feature``, ``ar1``,
    ``n_obs``. Subjects with fewer than ``min_obs`` valid points for a feature
    return NaN.
    """
    feats = [c for c in features if c in df.columns]
    use = df
    if headband_col and headband_col in df.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    use = use.sort_values([subject_col, time_col])

    rows: list[dict] = []
    for sid, sub in use.groupby(subject_col, sort=False):
        for f in feats:
            x = sub[f].to_numpy(dtype=float)
            x = x[~np.isnan(x)]
            if len(x) < min_obs or x.std() < 1e-9:
                rho = float("nan")
            else:
                a, b = x[:-1], x[1:]
                if a.std() < 1e-9 or b.std() < 1e-9:
                    rho = float("nan")
                else:
                    rho = float(np.corrcoef(a, b)[0, 1])
            rows.append({subject_col: sid, "feature": f, "ar1": rho, "n_obs": len(x)})
    return pd.DataFrame(rows)
