from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_multimodal_timeline(
    df: pd.DataFrame,
    subject_id: str,
    time_col: str = "Test_Time",
    channels: list[str] | None = None,
    hue: str | None = "Task_Type",
    figsize: tuple[float, float] = (12, 8),
    sharex: bool = True,
) -> plt.Figure:
    """
    Stacked line plots of selected channels for one participant.

    ``hue`` is passed to seaborn lineplot when present in ``df``; set ``None`` for a single color.
    """
    sub = df.loc[df["Subject_ID"] == subject_id].sort_values(time_col)
    if sub.empty:
        raise ValueError(f"No rows for Subject_ID={subject_id!r}")

    if channels is None:
        channels = [
            "EDA",
            "Alpha_AF7",
            "resmasknet_neutral",
        ]
    channels = [c for c in channels if c in sub.columns]
    if not channels:
        raise ValueError("No valid channels to plot; check column names.")

    n = len(channels)
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=sharex, layout="constrained")
    if n == 1:
        axes = [axes]

    palette = "husl" if hue and hue in sub.columns else None
    for ax, col in zip(axes, channels):
        if hue and hue in sub.columns:
            sns.lineplot(
                data=sub,
                x=time_col,
                y=col,
                hue=hue,
                ax=ax,
                legend=(ax is axes[-1]),
                palette=palette,
            )
        else:
            sns.lineplot(data=sub, x=time_col, y=col, ax=ax, color="C0")
        ax.set_ylabel(col)
    axes[-1].set_xlabel(time_col)
    fig.suptitle(f"Subject {subject_id}")
    return fig
