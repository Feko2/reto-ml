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


# -----------------------------
# Phenomenon 6 — transition corridor adaptation curves
# -----------------------------


def adaptation_curve(
    df: pd.DataFrame,
    features: Iterable[str],
    *,
    task_a: str,
    task_b: str,
    corridor_task: str | None = None,
    subject_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
    window_s: float = 30.0,
    rolling_s: float = 5.0,
    reference_tail_s: float = 10.0,
    swap_references: bool = False,
    headband_col: str | None = "HeadBandOn",
) -> pd.DataFrame:
    """Per-subject, per-second dual-distance adaptation curve across a task transition.

    For the corridor Task_A -> (optional corridor_task) -> Task_B, computes:
    - distance_to_source: rolling L2 distance to the established Task_A state
    - distance_to_target: rolling L2 distance to the established Task_B state

    Reference states are defined as the mean state vector over the last
    ``reference_tail_s`` seconds of each task's window.

    If ``swap_references`` is True, the Task_A and Task_B reference centroids are
    exchanged after estimation (same timeline and t=0 anchor). Use this as a
    label-permutation null: during the real target task, convergence should not
    occur quickly if the metric reflects task-specific reconfiguration.

    Parameters
    ----------
    task_a : str
        Task_Num of the source task (e.g. "2.1" for meditation).
    task_b : str
        Task_Num of the target task (e.g. "3.1" for math).
    corridor_task : str or None
        If provided, the intermediate task (e.g. self-report "2.2") whose full
        duration is included in the time-series between A and B.
    window_s : float
        Seconds to include from task_a (tail) and task_b (head).
    rolling_s : float
        Rolling-mean window in seconds for smoothing the state vector.
    reference_tail_s : float
        Seconds from end of task used to define the "reference" attractor.
    swap_references : bool
        If True, swap ref_a and ref_b before computing distances (reference-label
        permutation null; timeline unchanged).

    Returns
    -------
    DataFrame with columns: Subject_ID, t_relative (seconds, 0 = start of task_b),
    distance_to_source, distance_to_target, phase ('source', 'corridor', 'target').
    """
    feats = [c for c in features if c in df.columns]
    if not feats:
        raise ValueError("No requested features found in df")

    use = df.copy()
    if headband_col and headband_col in use.columns:
        use = use.loc[use[headband_col].fillna(0).astype(int) == 1]
    use = use.sort_values([subject_col, time_col])

    rows: list[dict] = []
    for sid, sub in use.groupby(subject_col, sort=False):
        sub = sub.reset_index(drop=True)
        tasks = sub[task_col].to_numpy()
        t = sub[time_col].to_numpy(dtype=float)
        arr = sub[feats].to_numpy(dtype=float)

        mask_a = tasks == task_a
        mask_b = tasks == task_b
        if not mask_a.any() or not mask_b.any():
            continue

        t_a_end = t[mask_a][-1]
        t_b_start = t[mask_b][0]
        t_b_end = t[mask_b][-1]

        ref_a_mask = mask_a & (t >= t_a_end - reference_tail_s)
        ref_a = np.nanmean(arr[ref_a_mask], axis=0) if ref_a_mask.sum() >= 2 else None

        ref_b_tail_start = max(t_b_start + window_s - reference_tail_s, t_b_start + 10.0)
        ref_b_mask = mask_b & (t >= ref_b_tail_start)
        if ref_b_mask.sum() < 2:
            ref_b_mask = mask_b & (t >= t_b_end - reference_tail_s)
        ref_b = np.nanmean(arr[ref_b_mask], axis=0) if ref_b_mask.sum() >= 2 else None

        if ref_a is None or ref_b is None:
            continue

        if swap_references:
            ref_a, ref_b = ref_b, ref_a

        window_start = t_a_end - window_s
        window_end = min(t_b_start + window_s, t_b_end)
        w_mask = (t >= window_start) & (t <= window_end)

        t_w = t[w_mask]
        arr_w = arr[w_mask]
        tasks_w = tasks[w_mask]

        if len(t_w) < int(rolling_s) + 2:
            continue

        roll_df = pd.DataFrame(arr_w, columns=feats)
        rolled = roll_df.rolling(int(rolling_s), min_periods=max(2, int(rolling_s) // 2)).mean()
        rolled_arr = rolled.to_numpy()

        t_zero = t_b_start
        for i in range(len(t_w)):
            rv = rolled_arr[i]
            if np.any(np.isnan(rv)):
                continue
            valid = ~(np.isnan(rv) | np.isnan(ref_a) | np.isnan(ref_b))
            if valid.sum() < max(1, len(feats) // 4):
                continue
            d_source = float(np.sqrt(np.sum((rv[valid] - ref_a[valid]) ** 2)))
            d_target = float(np.sqrt(np.sum((rv[valid] - ref_b[valid]) ** 2)))

            current_task = tasks_w[i]
            if current_task == task_a:
                phase = "source"
            elif corridor_task and current_task == corridor_task:
                phase = "corridor"
            else:
                phase = "target"

            rows.append({
                subject_col: sid,
                "t_relative": float(t_w[i] - t_zero),
                "distance_to_source": d_source,
                "distance_to_target": d_target,
                "phase": phase,
            })

    return pd.DataFrame(rows)


def convergence_time(
    curves: pd.DataFrame,
    *,
    threshold_mode: str = "crossing",
    subject_col: str = "Subject_ID",
) -> pd.DataFrame:
    """Per-subject time at which the brain has 'switched' to the target state.

    Parameters
    ----------
    threshold_mode : str
        - "crossing": first t_relative >= 0 where distance_to_target < distance_to_source
        - "stable": first t_relative >= 0 where distance_to_target stays below
          distance_to_source for at least 5 consecutive seconds.

    Returns one row per subject with ``convergence_t`` (seconds after task_b onset).
    """
    rows: list[dict] = []
    for sid, sub in curves.groupby(subject_col, sort=False):
        post = sub[sub["t_relative"] >= 0].sort_values("t_relative")
        if post.empty:
            rows.append({subject_col: sid, "convergence_t": float("nan")})
            continue

        below = (post["distance_to_target"].to_numpy()
                 < post["distance_to_source"].to_numpy())

        if threshold_mode == "crossing":
            idx = np.where(below)[0]
            ct = float(post["t_relative"].iloc[idx[0]]) if len(idx) > 0 else float("nan")
        elif threshold_mode == "stable":
            ct = float("nan")
            streak = 0
            for i, b in enumerate(below):
                if b:
                    streak += 1
                    if streak >= 5:
                        ct = float(post["t_relative"].iloc[i - 4])
                        break
                else:
                    streak = 0
        else:
            raise ValueError(f"Unknown threshold_mode: {threshold_mode!r}")

        rows.append({subject_col: sid, "convergence_t": ct})
    return pd.DataFrame(rows)


def convergence_onset_separation(
    curves: pd.DataFrame,
    *,
    subject_col: str = "Subject_ID",
) -> pd.DataFrame:
    """Per-subject distance gap at target onset (first t_relative >= 0).

    Returns ``gap = distance_to_target - distance_to_source``. Values near zero
    indicate the two references are equidistant (ambiguous / possible
    autocorrelation artefact). Negative gap means already closer to target ref.
    """
    rows: list[dict] = []
    for sid, sub in curves.groupby(subject_col, sort=False):
        post = sub[sub["t_relative"] >= 0].sort_values("t_relative")
        if post.empty:
            rows.append({
                subject_col: sid,
                "onset_gap": float("nan"),
                "onset_d_source": float("nan"),
                "onset_d_target": float("nan"),
            })
            continue
        row0 = post.iloc[0]
        ds = float(row0["distance_to_source"])
        dt = float(row0["distance_to_target"])
        rows.append({
            subject_col: sid,
            "onset_gap": dt - ds,
            "onset_d_source": ds,
            "onset_d_target": dt,
        })
    return pd.DataFrame(rows)


def summarise_convergence_null(
    observed: pd.DataFrame,
    permuted: pd.DataFrame,
    *,
    label: str = "",
    subject_col: str = "Subject_ID",
    conv_col: str = "convergence_t",
) -> dict:
    """Compare observed vs reference-swapped convergence times.

    Joins subjects present in both frames and reports medians, fraction
    converging by t=5s, and a paired Wilcoxon test (observed < permuted).
    """
    from scipy import stats as scipy_stats

    obs = observed[[subject_col, conv_col]].rename(columns={conv_col: "obs"})
    perm = permuted[[subject_col, conv_col]].rename(columns={conv_col: "perm"})
    merged = obs.merge(perm, on=subject_col, how="inner")
    valid = merged.dropna()
    out: dict = {"label": label, "n_paired": len(valid)}
    if valid.empty:
        out.update({
            "median_obs": float("nan"),
            "median_perm": float("nan"),
            "frac_obs_le_5s": float("nan"),
            "frac_perm_le_5s": float("nan"),
            "wilcoxon_p_less": float("nan"),
        })
        return out

    obs_v = valid["obs"].to_numpy()
    perm_v = valid["perm"].to_numpy()
    out["median_obs"] = float(np.nanmedian(obs_v))
    out["median_perm"] = float(np.nanmedian(perm_v))
    out["frac_obs_le_5s"] = float(np.mean(obs_v <= 5.0))
    out["frac_perm_le_5s"] = float(np.mean(perm_v <= 5.0))
    if len(valid) >= 5 and not np.allclose(obs_v, perm_v):
        try:
            _, p = scipy_stats.wilcoxon(obs_v, perm_v, alternative="less")
            out["wilcoxon_p_less"] = float(p)
        except ValueError:
            out["wilcoxon_p_less"] = float("nan")
    else:
        out["wilcoxon_p_less"] = float("nan")
    return out


def anticipatory_slope(
    curves: pd.DataFrame,
    *,
    late_corridor_s: float = 10.0,
    early_corridor_s: float = 10.0,
    subject_col: str = "Subject_ID",
) -> pd.DataFrame:
    """Per-subject slope of distance_to_target in late vs early corridor.

    A more negative late slope (compared to early) indicates the brain is
    already drifting toward the upcoming task before it officially starts.

    Returns one row per subject with early_slope, late_slope, and
    anticipation_delta (late - early; negative = anticipatory).
    """
    rows: list[dict] = []
    for sid, sub in curves.groupby(subject_col, sort=False):
        corridor = sub[sub["phase"] == "corridor"].sort_values("t_relative")
        if len(corridor) < 6:
            rows.append({
                subject_col: sid,
                "early_slope": float("nan"),
                "late_slope": float("nan"),
                "anticipation_delta": float("nan"),
            })
            continue

        t = corridor["t_relative"].to_numpy(dtype=float)
        d = corridor["distance_to_target"].to_numpy(dtype=float)
        t_min, t_max = t[0], t[-1]
        duration = t_max - t_min

        if duration < early_corridor_s + late_corridor_s:
            split = t_min + duration / 2
            early_mask = t <= split
            late_mask = t > split
        else:
            early_mask = t <= t_min + early_corridor_s
            late_mask = t >= t_max - late_corridor_s

        def _slope(t_seg, d_seg):
            if len(t_seg) < 3 or np.std(t_seg) < 1e-9:
                return float("nan")
            return float(np.polyfit(t_seg, d_seg, 1)[0])

        es = _slope(t[early_mask], d[early_mask])
        ls = _slope(t[late_mask], d[late_mask])
        rows.append({
            subject_col: sid,
            "early_slope": es,
            "late_slope": ls,
            "anticipation_delta": ls - es if np.isfinite(ls) and np.isfinite(es) else float("nan"),
        })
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
