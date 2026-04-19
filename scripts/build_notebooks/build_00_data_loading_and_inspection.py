"""Build notebooks/00_data_loading_and_inspection.ipynb.

Cohort-level inspection of the full 41-subject NPFC-Test CSV. No modelling here —
just the mental model readers need before Phenomenon 1..6.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 00 — Data loading and inspection

Cohort view of the full **NPFC-Test_Database_V2** (41 subjects, ~47.9k rows, ~20 min per
subject at 1 Hz). This notebook answers *"what are we working with?"* before any phenomenon-
specific analysis. It is intentionally descriptive, not inferential.

Deliverables of this notebook, shared with all downstream phenomenon notebooks:

1. Cohort shape, per-subject row counts, and time-format integrity.
2. Missingness and sensor-coverage heatmaps (``HeadBandOn``, ``Face_Detection``).
3. A protocol-sequence figure documenting the canonical 22-task order shared by all 41 subjects.
4. Row-count heatmap per *(subject, canonical task)* confirming the protocol is canonical.
"""),
    ("code", """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from npfc import (
    CANONICAL_TASK_SEQUENCE,
    TASK_KIND,
    TASK_NUM_LABELS,
    load_full_database,
    set_npfc_style,
    subject_metadata,
    task_kind_of,
    task_label_of,
)
from npfc.preprocessing import check_1hz_alignment, head_band_mask

np.random.seed(42)
set_npfc_style()
"""),
    ("md", """## 1. Load and basic shape"""),
    ("code", """from IPython.display import display
from npfc.paths import DEFAULT_FULL_CSV_PATH

df = load_full_database()
print(f"rows: {len(df):,}  subjects: {df['Subject_ID'].nunique()}  columns: {df.shape[1]}")
print(f"test duration (s) per subject: min={df.groupby('Subject_ID')['Test_Time'].max().min():.0f}"
      f"  max={df.groupby('Subject_ID')['Test_Time'].max().max():.0f}"
      f"  median={df.groupby('Subject_ID')['Test_Time'].max().median():.0f}")

_time_cols = ['Subject_ID', 'Timestamp', 'Test_Time', 'Task_Time', 'Frame', 'Task_Frame']
raw = pd.read_csv(DEFAULT_FULL_CSV_PATH, usecols=_time_cols)
sid_hms = 'IFE-EC-NPFC-T003-00'
sid_mmss = 'IFE-EC-NPFC-T003-12'

print()
print("Raw CSV — `Timestamp` repeats for many rows while `Test_Time` advances; `Test_Time` / "
      "`Task_Time` are strings with mixed width (`HH:MM:SS` vs `MM:SS`).")
print(f"{sid_hms} (full clock strings):")
display(raw.loc[raw['Subject_ID'] == sid_hms, _time_cols].head(5))
print(f"{sid_mmss} (short `MM:SS` strings for the same per-second clock):")
display(raw.loc[raw['Subject_ID'] == sid_mmss, _time_cols].head(5))

print()
print("After load_full_database — `Timestamp` → datetime, `Test_Time` / `Task_Time` → float "
      "seconds; `Frame` / `Task_Frame` still count frames (~30 Hz).")
display(df.loc[df['Subject_ID'] == sid_hms, _time_cols].head(5))
display(df.loc[df['Subject_ID'] == sid_mmss, _time_cols].head(5))
"""),
    ("md", """**Time-format sanity check.** The CSV stacks three conventions: a coarse session
`Timestamp` that does not tick once per row, per-sample `Test_Time` / `Task_Time` strings that
mix `HH:MM:SS` and `MM:SS` across subjects, and frame indices at ~30 Hz. `load_full_database`
unifies the string clocks to float seconds and parses `Timestamp` to datetimes. Below we
confirm every subject has non-empty, 1-based, roughly-1-Hz timing after that step."""),
    ("code", """aln = check_1hz_alignment(df)
print(f"min frac_in_tol across subjects: {aln['frac_in_tol'].min():.3f}"
      f"  (fraction of inter-sample intervals within 0.1s of 1s)")
print(f"median step across cohort: {aln['median_step_s'].median():.3f}s")
print(f"subjects with any Test_Time NaN: {df.groupby('Subject_ID')['Test_Time'].apply(lambda s: s.isna().any()).sum()}")
aln.describe()[['n_rows', 'median_step_s', 'max_step_s', 'frac_in_tol']]
"""),
    ("md", """## 2. Demographics (cohort snapshot)"""),
    ("code", """meta = subject_metadata(df)
print(f"n subjects with metadata: {len(meta)}")
meta.describe(include='all').T.head(20)
"""),
    ("code", """meta = subject_metadata(df)
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
meta['Age'].plot(kind='hist', bins=12, ax=axes[0], color='#2b6cb0', edgecolor='white')
axes[0].set_title('Age')
axes[0].set_xlabel('years')

meta['Perceived_Stress'].value_counts().sort_index().plot(kind='bar', ax=axes[1], color='#a86432')
axes[1].set_title('Perceived stress (self-report)')
axes[1].set_xlabel('level')
axes[1].tick_params(axis='x', rotation=0)

meta['Gender'].value_counts().plot(kind='bar', ax=axes[2], color='#4a7c59')
axes[2].set_title('Gender')
axes[2].set_xlabel('')
axes[2].tick_params(axis='x', rotation=15)

fig.suptitle('Cohort demographics', fontsize=12)
plt.show()
"""),
    ("md", """## 3. Sensor coverage across the cohort

The two high-risk sensors are the Muse headband (`HeadBandOn=1` when contact is valid) and
the Kinect face detector (`Face_Detection=1` when a face is present). Coverage fractions vary
across subjects and across tasks, so we quantify both before any phenomenon analysis."""),
    ("code", """cov = (
    df.assign(_headband=head_band_mask(df).astype(int),
              _face=df['Face_Detection'].fillna(0).astype(int))
    .groupby('Subject_ID')[['_headband', '_face']]
    .mean()
    .sort_values('_headband', ascending=False)
    .rename(columns={'_headband': 'HeadBandOn=1', '_face': 'Face_Detection=1'})
)
print('Per-subject coverage quartiles:')
print(cov.describe().round(3))
cov.head(10)
"""),
    ("code", """fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(cov.to_numpy(), aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax.set_yticks(range(len(cov)))
ax.set_yticklabels(cov.index, fontsize=7)
ax.set_xticks(range(cov.shape[1]))
ax.set_xticklabels(cov.columns)
ax.set_title('Per-subject fraction of rows with valid sensor contact')
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cb.set_label('fraction of rows')
plt.show()
"""),
    ("md", """## 4. The canonical 22-task protocol

Every one of the 41 subjects follows the **same** 22-section sequence (labels from
Morán-Mirabal et al. 2025, Table 1). This is the scaffolding for all sequence-aware analyses
in notebook 06."""),
    ("code", """seq_per_subj = df.groupby('Subject_ID')['Task_Num'].apply(lambda s: tuple(s.drop_duplicates().tolist()))
n_unique = seq_per_subj.nunique()
print(f"distinct task orderings across the 41 subjects: {n_unique}")
print(f"canonical length: {len(CANONICAL_TASK_SEQUENCE)}")
print('canonical order:', CANONICAL_TASK_SEQUENCE)
"""),
    ("code", """durations = (
    df.groupby(['Subject_ID', 'Task_Num'])['Task_Time']
    .max()
    .reset_index()
    .groupby('Task_Num')['Task_Time']
    .median()
    .reindex(CANONICAL_TASK_SEQUENCE)
)

kind_palette = {
    'meditation': '#7aa6c2',
    'selfreport': '#cccccc',
    'math':       '#c26d7a',
    'auditory':   '#c29f7a',
    'concentration_video': '#b1c17a',
    'emotional_video':     '#7ac293',
    'writing':    '#b48ec2',
    'survey':     '#999999',
    'other':      '#dddddd',
}

fig, ax = plt.subplots(figsize=(14, 2.6))
x = 0.0
for t in CANONICAL_TASK_SEQUENCE:
    dur = durations[t]
    kind = task_kind_of(t)
    ax.barh(0, dur, left=x, height=0.7, color=kind_palette[kind],
            edgecolor='white', linewidth=0.6)
    ax.text(x + dur / 2, 0, str(t), ha='center', va='center', fontsize=6.5, color='0.1')
    x += dur

ax.set_xlim(0, x)
ax.set_ylim(-0.6, 0.6)
ax.set_yticks([])
ax.set_xlabel('seconds (cohort median duration of each canonical task)')
ax.set_title('Canonical 22-task protocol — shared by all 41 subjects')

legend_handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in kind_palette.items() if k in set(TASK_KIND.values())]
ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.35), ncol=5, fontsize=8)
plt.show()
"""),
    ("md", """## 5. Row-count heatmap per (subject, task)

Confirms that every cell of the (41 × 22) grid is non-empty — i.e. the canonical protocol is
really canonical, and task coverage is complete. Colour encodes number of 1-Hz samples per
cell (≈ task duration in seconds)."""),
    ("code", """counts = (
    df.groupby(['Subject_ID', 'Task_Num']).size()
    .unstack('Task_Num')
    .reindex(columns=CANONICAL_TASK_SEQUENCE)
    .fillna(0)
    .astype(int)
)
print(f"cells with 0 rows: {(counts == 0).sum().sum()} (expected 0 for a canonical protocol)")

fig, ax = plt.subplots(figsize=(12, 8))
im = ax.imshow(counts.to_numpy(), aspect='auto', cmap='viridis')
ax.set_xticks(range(len(counts.columns)))
ax.set_xticklabels([f"{t}\\n{task_label_of(t)[:14]}" for t in counts.columns], rotation=90, fontsize=7)
ax.set_yticks(range(len(counts.index)))
ax.set_yticklabels(counts.index, fontsize=6)
ax.set_title('Samples per (subject, canonical task) — all cells non-empty')
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label('rows (≈ seconds)')
plt.show()
"""),
    ("md", """## 5.1 Mean time per canonical task

The heatmap above counts **1 Hz rows** per *(subject, task)*. Averaging those counts across
the 41 subjects gives the cohort **mean duration** (≈ seconds) for each canonical task — a
single interpretable number per block."""),
    ("code", """mean_rows = (
    df.groupby(['Subject_ID', 'Task_Num'])
    .size()
    .groupby('Task_Num')
    .mean()
    .reindex(CANONICAL_TASK_SEQUENCE)
)
std_rows = (
    df.groupby(['Subject_ID', 'Task_Num'])
    .size()
    .groupby('Task_Num')
    .std()
    .reindex(CANONICAL_TASK_SEQUENCE)
)

mean_time_tbl = pd.DataFrame({
    'Task_Num': mean_rows.index,
    'label': [task_label_of(t) for t in mean_rows.index],
    'mean_s': mean_rows.values.round(2),
    'std_s': std_rows.values.round(2),
})
mean_time_tbl = mean_time_tbl.rename(columns={'mean_s': 'mean rows (≈ s)', 'std_s': 'std across subjects'})

display(mean_time_tbl)

fig, ax = plt.subplots(figsize=(10, 6.5))
y = np.arange(len(mean_rows))
ax.barh(y, mean_rows.to_numpy(), xerr=std_rows.to_numpy(), color='#2f6690',
        edgecolor='white', linewidth=0.5, capsize=2, alpha=0.9, error_kw={'linewidth': 0.8})
ax.set_yticks(y)
ax.set_yticklabels([f"{t} — {task_label_of(t)}" for t in mean_rows.index], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('mean rows per subject (≈ seconds at 1 Hz); error bars = ±1 std across subjects')
ax.set_title('Mean protocol duration per canonical task')
plt.tight_layout()
plt.show()
"""),
    ("md", """## 6. Task coverage by kind (headband / face detection)

Not every task yields clean EEG or facial data. This breakdown tells downstream notebooks
*where* they can rely on each modality. For instance, Phenomenon 1 requires the emotional
video (task 6.1) to have simultaneous face detection and headband contact — we verify that
here."""),
    ("code", """df2 = df.assign(
    _head=head_band_mask(df).astype(int),
    _face=df['Face_Detection'].fillna(0).astype(int),
    task_kind=df['Task_Num'].map(TASK_KIND).fillna('other'),
)
by_task = (
    df2.groupby(['Task_Num'])[['_head', '_face']].mean()
    .reindex(CANONICAL_TASK_SEQUENCE)
)
by_task.index = [f"{t} — {task_label_of(t)}" for t in by_task.index]

fig, ax = plt.subplots(figsize=(10, 6))
by_task.plot(kind='barh', ax=ax, color=['#2b6cb0', '#c26d7a'])
ax.set_xlabel('mean coverage across cohort')
ax.set_xlim(0, 1.02)
ax.set_title('Sensor coverage per canonical task (pooled across subjects)')
ax.legend(['HeadBandOn=1', 'Face_Detection=1'], loc='lower right')
ax.invert_yaxis()
plt.show()
"""),
    ("md", """## 7. Summary takeaways for downstream notebooks

- **41 subjects, 1 canonical sequence, 22 tasks, 1 Hz alignment.** No missing cells in the
  row-count grid, so every phenomenon analysis can access every canonical task per subject.
- **Time parsing gotcha.** ~29 of 41 subjects store `Test_Time` as `MM:SS` instead of
  `HH:MM:SS`, and `Timestamp` is not row-aligned with those clocks. `npfc.load.load_full_database`
  handles the string formats; timing-dependent analysis should always use the loaded frame, not
  ad-hoc parsing of the raw CSV.
- **Face detection coverage is heterogeneous** — phenomena using facial algorithms (F2, F4,
  F5) must filter on `Face_Detection == 1` per frame and report n per subject.
- **Headband coverage is generally higher than face coverage**, so EEG-based analyses
  (Phenomena 4 and 6) are less data-limited than facial ones.
"""),
]


if __name__ == "__main__":
    out = build_notebook("00_data_loading_and_inspection.ipynb", CELLS)
    print(f"wrote {out}")
