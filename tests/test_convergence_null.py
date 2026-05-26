"""Tests for convergence permutation-null helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from npfc.metrics import (
    adaptation_curve,
    convergence_onset_separation,
    convergence_time,
    summarise_convergence_null,
)


def _synthetic_transition_df() -> pd.DataFrame:
    """Two tasks: source low, target high on one feature; 1 Hz, 60 s each."""
    rows = []
    for task, base in [("A", 0.0), ("C", 5.0), ("B", 10.0)]:
        for t in range(60):
            rows.append({
                "Subject_ID": "S1",
                "Task_Num": task,
                "Test_Time": float(t + {"A": 0, "C": 60, "B": 120}[task]),
                "HeadBandOn": 1,
                "f1": base + 0.1 * np.sin(t / 5),
                "f2": base * 0.5,
            })
    return pd.DataFrame(rows)


def test_swap_references_inverts_onset_gap_sign():
    df = _synthetic_transition_df()
    feats = ["f1", "f2"]
    obs = adaptation_curve(
        df, feats, task_a="A", task_b="B", corridor_task="C",
        window_s=30.0, rolling_s=3.0, reference_tail_s=10.0,
        headband_col=None,
    )
    perm = adaptation_curve(
        df, feats, task_a="A", task_b="B", corridor_task="C",
        window_s=30.0, rolling_s=3.0, reference_tail_s=10.0,
        swap_references=True, headband_col=None,
    )
    assert not obs.empty and not perm.empty
    g_obs = convergence_onset_separation(obs)["onset_gap"].iloc[0]
    g_perm = convergence_onset_separation(perm)["onset_gap"].iloc[0]
    assert g_obs < 0  # closer to target ref at onset
    assert g_perm > 0  # swapped: closer to wrong "target" (source centroid)


def test_summarise_convergence_null_keys():
    obs = pd.DataFrame({"Subject_ID": ["S1"], "convergence_t": [2.0]})
    perm = pd.DataFrame({"Subject_ID": ["S1"], "convergence_t": [20.0]})
    out = summarise_convergence_null(obs, perm, label="test")
    assert out["label"] == "test"
    assert out["median_obs"] == 2.0
    assert out["median_perm"] == 20.0
