"""Publication-quality plotting helpers for the NPFC-Test cohort analyses."""

from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------
# Style
# -----------------------------

_NPFC_RC = {
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "figure.constrained_layout.use": True,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "font.family": "DejaVu Sans",
    "lines.linewidth": 1.4,
    "image.cmap": "viridis",
}


def set_npfc_style() -> None:
    """Apply the shared matplotlib rcParams used across all NPFC figures."""
    mpl.rcParams.update(_NPFC_RC)


# -----------------------------
# Subject metadata (kept from legacy viz)
# -----------------------------

def subject_metadata(df: pd.DataFrame) -> pd.DataFrame:
    from npfc.schema import METADATA_COLUMNS

    cols = ["Subject_ID"] + [c for c in METADATA_COLUMNS if c in df.columns]
    return df[cols].drop_duplicates(subset=["Subject_ID"]).reset_index(drop=True)


def plot_multimodal_timeline(
    df: pd.DataFrame,
    subject_id: str,
    *,
    channels: list[str],
    time_col: str = "Test_Time",
    hue: str | None = "Task_Type",
    figsize: tuple[float, float] = (12, 2.4),
) -> plt.Figure:
    """Stacked per-channel timeline for a single subject; optional task shading."""
    sub = df.loc[df["Subject_ID"] == subject_id].sort_values(time_col).reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows for subject_id={subject_id!r}")

    n = len(channels)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(figsize[0], figsize[1] * n))
    if n == 1:
        axes = np.array([axes])

    if hue and hue in sub.columns:
        tasks = sub[hue].to_numpy()
        t = sub[time_col].to_numpy()
        cmap = plt.get_cmap("tab10")
        uniq = np.unique(tasks[~pd.isna(tasks)])
        color_of = {u: cmap(i % 10) for i, u in enumerate(uniq)}
        for ax in axes:
            start = 0
            for i in range(1, len(tasks) + 1):
                if i == len(tasks) or tasks[i] != tasks[start]:
                    ax.axvspan(t[start], t[i - 1], color=color_of.get(tasks[start], "#dddddd"), alpha=0.2)
                    start = i

    for ax, col in zip(axes.flat, channels):
        if col not in sub.columns:
            raise KeyError(f"Missing column {col!r}")
        ax.plot(sub[time_col], sub[col], color="0.15", lw=0.9)
        ax.set_ylabel(col, fontsize=9)

    axes[-1].set_xlabel(time_col)
    fig.suptitle(str(subject_id), fontsize=11)
    return fig


# -----------------------------
# Cohort helpers
# -----------------------------

def plot_event_overlay(
    df: pd.DataFrame,
    *,
    subject_ids: Sequence[str],
    t0_task: str,
    channels: Sequence[str],
    window_s: tuple[float, float] = (-30.0, 30.0),
    group_col: str = "Subject_ID",
    task_col: str = "Task_Num",
    time_col: str = "Test_Time",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Plot each channel vs. seconds-from-task-onset for the chosen subjects.

    Used in F1 panel (a) to show who moves first when the emotional video starts.
    """
    fig = None
    n = len(channels)
    if ax is None:
        fig, axes = plt.subplots(n, 1, sharex=True, figsize=(7.5, 2.1 * n))
        if n == 1:
            axes = np.array([axes])
    else:
        axes = np.atleast_1d(ax)

    cmap = plt.get_cmap("tab10")
    for ci, ch in enumerate(channels):
        a = axes[ci]
        for si, sid in enumerate(subject_ids):
            sub = df.loc[df[group_col] == sid].sort_values(time_col)
            task_rows = sub.loc[sub[task_col] == t0_task]
            if task_rows.empty:
                continue
            t_onset = task_rows[time_col].iloc[0]
            t = sub[time_col].to_numpy() - t_onset
            m = (t >= window_s[0]) & (t <= window_s[1])
            a.plot(t[m], sub[ch].to_numpy()[m], color=cmap(si % 10), lw=1.1, alpha=0.85, label=str(sid))
        a.axvline(0.0, color="0.2", lw=0.8, ls="--", alpha=0.6)
        a.set_ylabel(ch, fontsize=10)
    axes[-1].set_xlabel(f"seconds from onset of task {t0_task}")
    axes[0].legend(loc="upper right", ncol=len(subject_ids), fontsize=8)
    if fig is not None:
        fig.suptitle(f"Event-aligned overlay around task {t0_task}", fontsize=11)
        return fig
    return axes[0].figure


def plot_ribbon(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    group_col: str = "Subject_ID",
    ci: float = 0.95,
    ax: plt.Axes | None = None,
    label: str | None = None,
    color: str | None = None,
) -> plt.Axes:
    """Draw a cohort mean ± CI ribbon for ``y`` vs. ``x`` across subjects.

    Assumes ``df`` is already aligned on ``x`` (e.g. ``t_from_onset``).
    """
    ax = ax or plt.gca()
    wide = df.pivot_table(index=x, columns=group_col, values=y, aggfunc="mean").sort_index()
    n = wide.count(axis=1)
    mu = wide.mean(axis=1)
    sd = wide.std(axis=1)
    z = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(ci, 1.96)
    se = sd / np.sqrt(n.where(n > 0))
    lo, hi = mu - z * se, mu + z * se
    (line,) = ax.plot(mu.index, mu.values, lw=1.5, label=label, color=color)
    ax.fill_between(mu.index, lo.values, hi.values, alpha=0.2, color=line.get_color())
    return ax


def plot_lag_heatmap(
    lag_profiles: Iterable,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    cmap: str = "RdBu_r",
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> plt.Axes:
    """Stack per-subject lag profiles as a heatmap (one row per subject).

    Expects iterables of objects with attributes ``lags``, ``values``, ``subject_id``.
    """
    ax = ax or plt.gca()
    lp_list = list(lag_profiles)
    if not lp_list:
        ax.text(0.5, 0.5, "no lag profiles", ha="center", va="center", transform=ax.transAxes)
        return ax
    lags = lp_list[0].lags
    mat = np.vstack([p.values for p in lp_list])
    order = np.argsort([p.argmax_lag if np.isfinite(p.argmax_lag) else 0 for p in lp_list])
    mat = mat[order]
    ids = [lp_list[i].subject_id for i in order]
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[lags[0] - 0.5, lags[-1] + 0.5, len(ids) - 0.5, -0.5],
    )
    ax.axvline(0.0, color="0.15", lw=0.6, ls="--")
    ax.set_xlabel("lag (s)")
    ax.set_ylabel("subject (sorted by argmax lag)")
    if title:
        ax.set_title(title)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label("Pearson r")
    return ax


def plot_quadrant(
    df: pd.DataFrame,
    *,
    xcol: str,
    ycol: str,
    color_by: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
    xref: float | None = None,
    yref: float | None = None,
    annotate: bool = False,
    label_col: str = "Subject_ID",
) -> plt.Axes:
    """Scatter with optional reference lines to split the plane into 4 quadrants."""
    ax = ax or plt.gca()
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()
    if color_by and color_by in df.columns:
        c = df[color_by].to_numpy()
        sc = ax.scatter(x, y, c=c, s=36, cmap="viridis", edgecolor="white", linewidth=0.5)
        cb = ax.figure.colorbar(sc, ax=ax, pad=0.02, fraction=0.04)
        cb.set_label(color_by)
    else:
        ax.scatter(x, y, color="#2b6cb0", s=36, edgecolor="white", linewidth=0.5)
    if xref is not None:
        ax.axvline(xref, color="0.3", lw=0.7, ls="--")
    if yref is not None:
        ax.axhline(yref, color="0.3", lw=0.7, ls="--")
    if annotate and label_col in df.columns:
        for xi, yi, lab in zip(x, y, df[label_col].to_numpy()):
            ax.annotate(str(lab), (xi, yi), fontsize=7, alpha=0.7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    if title:
        ax.set_title(title)
    return ax


def plot_confusion(
    cm: pd.DataFrame,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    normalize: bool = True,
    cmap: str = "Blues",
) -> plt.Axes:
    """Annotated heatmap for a confusion matrix (Pandas DataFrame in, axis out)."""
    ax = ax or plt.gca()
    mat = cm.to_numpy().astype(float)
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        mat = mat / row_sums
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0 if normalize else mat.max())
    ax.set_xticks(range(len(cm.columns)))
    ax.set_xticklabels(cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)))
    ax.set_yticklabels(cm.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(
                j, i,
                f"{v:.2f}" if normalize else f"{int(v)}",
                ha="center", va="center",
                fontsize=8,
                color="white" if v > (0.5 if normalize else mat.max() * 0.5) else "0.15",
            )
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
    cb.set_label("row-normalised rate" if normalize else "count")
    ax.set_xlabel("SVM argmax")
    ax.set_ylabel("ResMaskNet argmax")
    if title:
        ax.set_title(title)
    return ax


def save_figure(fig: plt.Figure, path: str | "Path", *, dpi: int = 300) -> None:  # noqa: F821
    """Save ``fig`` to ``path`` at the common 300 dpi and close it to free memory."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
