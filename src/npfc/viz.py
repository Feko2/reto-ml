from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
    """Stacked time-series panels; optional hue shades background by task segments."""
    sub = df.loc[df["Subject_ID"] == subject_id].sort_values(time_col).reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows for subject_id={subject_id!r}")

    n = len(channels)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(figsize[0], figsize[1] * n), layout="constrained")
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
                    ax.axvspan(t[start], t[i - 1], color=color_of.get(tasks[start], "#dddddd"), alpha=0.25)
                    start = i

    for ax, col in zip(axes.flat, channels):
        if col not in sub.columns:
            raise KeyError(f"Missing column {col!r}")
        ax.plot(sub[time_col], sub[col], color="0.15", lw=0.9)
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel(time_col)
    fig.suptitle(f"{subject_id}", fontsize=11)
    return fig
