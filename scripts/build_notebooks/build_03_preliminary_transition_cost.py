"""Build notebooks/03_preliminary_transition_cost.ipynb.

Preliminary cost-of-change experiment on the 20-feature EEG band x channel matrix
plus the autonomic block (EDA, BVP, Temperature). Replaces the four task-specific
notebooks the original plan committed to (Phen 4 / 5 / 6 + sequence dynamics).

Tests the central RQ from docs/intro y concepto 1.docx ("does the multimodal
state reorganize at task boundaries, or does it drift continuously?") on the
variables we trust after the 70.3% facial algorithm disagreement reported in
nb02. Outputs F3_preliminary_transition_cost.png.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 03 — Preliminary transition cost (EEG band x channel + autonomic)

> *Is there a measurable cost of change at task-type transitions in EEG band power
> and autonomic signals?*

This notebook is the iteration gate. It tests the central RQ from the intro
doc on the variables that survived nb02 — the **20 EEG band x channel features**
(Delta, Theta, Alpha, Beta, Gamma x TP9, AF7, AF8, TP10) plus EDA, BVP and
Temperature — and refuses to commit to the four task-specific notebooks the
original plan asked for until we have looked at three numbers:

1. A band-by-task activation heatmap (does the protocol actually move EEG bands
   in the directions the literature predicts?).
2. Per-subject per-boundary L2 distance between pre/post 10-s state vectors,
   compared to a within-task null built by random shuffling (is the boundary
   distance bigger than what we get inside a stationary task?).
3. Per-band per-subject lag-1 autocorrelation (Kuppens, Allen & Sheeber 2010
   inertia, applied at 1-Hz physiological scale — Gap 2 in the intro doc).

The decision rule for what gets built next sits at the bottom of this notebook
under "Iteration gate".

Theoretical anchors:
- Klimesch (1999), *EEG alpha and theta oscillations reflect cognitive and memory performance*. Alpha decrease over posterior sites and frontal beta/theta increase under load.
- Coan & Allen (2004), *Frontal EEG asymmetry as a moderator and mediator of emotion*. Frontal alpha asymmetry (AF7 vs AF8) under emotional video.
- Kuppens, Allen & Sheeber (2010), *Emotional inertia and psychological maladjustment*. Lag-1 autocorrelation as the canonical inertia operationalisation.
- Cabrieto et al. (2017), *Capturing correlation changes by applying kernel change point detection*. Unsupervised change-point detection for the Branch B alternative.

This notebook produces **F3** (3-panel composite), saved to
`outputs/figures/F3_preliminary_transition_cost.png`.
"""),
    ("code", """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from npfc import (
    FIGURES_DIR,
    load_full_database,
    save_figure,
    set_npfc_style,
)
from npfc.preprocessing import (
    add_sequence_columns,
    autonomic_columns,
    band_channel_matrix,
    head_band_mask,
    state_vector_columns,
    zscore_per_subject,
)
from npfc.metrics import (
    band_activation_by_task,
    lag1_autocorr_per_subject,
    state_distance_at_boundary,
    within_task_null_distances,
)

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, derive sequence columns, and per-subject z-score

The state vector for every analysis below is the 23-feature column list returned
by `state_vector_columns()` (20 EEG band x channel + EDA + BVP + Temperature),
per-subject z-scored. EEG features are masked to `HeadBandOn == 1` rows inside
the metric helpers so the per-subject z-score is computed on all rows, but
boundary distances and band activation are only counted on valid headband rows.
"""),
    ("code", """df = load_full_database()
df = add_sequence_columns(df)

state_cols = state_vector_columns()
eeg_cols = band_channel_matrix()
auto_cols = autonomic_columns()

df = zscore_per_subject(df, state_cols)
state_cols_z = [f'{c}_z' for c in state_cols]
eeg_cols_z = [f'{c}_z' for c in eeg_cols]
auto_cols_z = [f'{c}_z' for c in auto_cols]

n_subjects = df['Subject_ID'].nunique()
n_boundaries = (df.groupby('Subject_ID')['Task_Num']
                  .apply(lambda s: (s.values[1:] != s.values[:-1]).sum())
                  .sum())

print(f'subjects               : {n_subjects}')
print(f'rows                   : {len(df):,}')
print(f'state-vector features  : {len(state_cols)} ({len(eeg_cols)} EEG + {len(auto_cols)} autonomic)')
print(f'task-kind labels seen  : {sorted(df["task_kind"].unique())}')
print(f'total boundaries (cohort): {int(n_boundaries)}')
print(f'headband-valid fraction: {head_band_mask(df).mean():.2%}')
"""),
    ("md", """## 2. Pre-registered hypotheses for the band-by-task heatmap

These are the directional predictions before looking at the heatmap. We will
mark each in the heatmap with a thin border so a reviewer can see what was
predicted vs. what landed.

| Task kind         | Channel(s)             | Band  | Direction | Source              |
|-------------------|------------------------|-------|-----------|---------------------|
| math              | TP9, TP10 (posterior)  | Alpha | down      | Klimesch 1999       |
| math              | AF7, AF8 (frontal)     | Beta  | up        | Klimesch 1999       |
| meditation        | all                    | Alpha | up        | Cahn & Polich 2006  |
| meditation        | all                    | Theta | up        | Cahn & Polich 2006  |
| writing           | AF7, AF8               | Theta | up        | Klimesch 1999       |
| emotional_video   | AF7 vs AF8 asymmetry   | Alpha | varies    | Coan & Allen 2004   |
"""),
    ("code", """PRE_REG = [
    ('math',            ['Alpha_TP9', 'Alpha_TP10'], 'down'),
    ('math',            ['Beta_AF7', 'Beta_AF8'],    'up'),
    ('meditation',      ['Alpha_TP9', 'Alpha_AF7', 'Alpha_AF8', 'Alpha_TP10'], 'up'),
    ('meditation',      ['Theta_TP9', 'Theta_AF7', 'Theta_AF8', 'Theta_TP10'], 'up'),
    ('writing',         ['Theta_AF7', 'Theta_AF8'],  'up'),
]
"""),
    ("md", """## 3. Panel 1 — band-by-task activation heatmap

Cohort-mean z-score per (task_kind, EEG feature). Two-step aggregation
(per-subject mean -> cohort mean) so subjects with longer task windows do not
dominate."""),
    ("code", """activation = band_activation_by_task(df, [f'{c}_z' for c in eeg_cols], group_col='task_kind')
auto_activation = band_activation_by_task(df, [f'{c}_z' for c in auto_cols], group_col='task_kind')

task_order = [k for k in ['meditation', 'selfreport', 'math', 'auditory',
                          'concentration_video', 'emotional_video',
                          'writing', 'survey'] if k in activation.index]
activation = activation.loc[task_order]
auto_activation = auto_activation.loc[task_order]
print('Cohort-mean z-score by task_kind (EEG, first 6 features):')
print(activation.iloc[:, :6].round(2).to_string())
print('\\nCohort-mean z-score by task_kind (autonomic):')
print(auto_activation.round(2).to_string())
"""),
    ("md", """## 4. Panel 2 — boundary cost-of-change vs within-task null

Per (subject, canonical boundary): L2 distance between the 10-s pre and 10-s
post mean of the 23-feature state vector. Null distribution: 30 random within-
task pairs per (subject, task) of the same window size."""),
    ("code", """boundary = state_distance_at_boundary(
    df, state_cols_z,
    pre_s=10.0, post_s=10.0,
    transition_col='transition_kind',
)
null = within_task_null_distances(
    df, state_cols_z,
    pre_s=10.0, post_s=10.0,
    n_shuffles_per_task=30, rng_seed=42,
)
print(f'boundary observations: {len(boundary):,}')
print(f'null shuffles        : {len(null):,}')
print('\\nboundary distance summary:')
print(boundary['distance'].describe().round(2))
print('\\nby transition_kind:')
print(boundary.groupby('transition_kind')['distance'].describe().round(2))
print('\\nnull distance summary:')
print(null['distance'].describe().round(2))

null_p50, null_p95 = null['distance'].quantile([0.50, 0.95])
above_p95 = {
    k: float((g['distance'] > null_p95).mean())
    for k, g in boundary.groupby('transition_kind')
}
print(f'\\nnull median: {null_p50:.2f}  null 95th pct: {null_p95:.2f}')
print(f'fraction of boundaries above null 95th pct, by transition_kind: {above_p95}')
"""),
    ("md", """## 5. Panel 3 — per-band lag-1 autocorrelation

Per subject, per feature. High AR(1) (close to 1.0) means the modality is
sluggish and any boundary distance is partly "the signal hasn't moved yet"
rather than a real reorganisation; low AR(1) means changes propagate fast."""),
    ("code", """ar1_long = lag1_autocorr_per_subject(df, state_cols_z, min_obs=120)
print(f'rows: {len(ar1_long):,}  subjects with values: {ar1_long.dropna(subset=["ar1"])["Subject_ID"].nunique()}')
print('\\nmean lag-1 autocorrelation per feature (top 8 + autonomic):')
ar1_summary = (ar1_long.groupby('feature')['ar1']
                       .agg(['mean', 'std', 'count'])
                       .round(3)
                       .sort_values('mean', ascending=False))
print(ar1_summary.head(12).to_string())

# group features for the density plot: 4 representative summaries
def feature_group(name: str) -> str:
    if name.startswith('Alpha_AF') or name.startswith('Beta_AF') or name.startswith('Theta_AF'):
        return name.split('_')[0] + '_frontal'
    if name in ('EDA_z', 'BVP_z', 'Temperature_z'):
        return name.replace('_z', '')
    return None  # type: ignore[return-value]

ar1_long['group'] = ar1_long['feature'].map(feature_group)
density_groups = ar1_long.dropna(subset=['group']).copy()
group_means = (density_groups.dropna(subset=['ar1'])
                              .groupby(['Subject_ID', 'group'])['ar1']
                              .mean()
                              .reset_index())
print('\\nper-subject group-mean AR(1) summary:')
print(group_means.groupby('group')['ar1'].describe().round(2))
"""),
    ("md", """## 6. Compose Figure F3 (three-panel composite)"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1.2, 1.0], hspace=0.55, wspace=0.3,
                      left=0.07, right=0.97, top=0.93, bottom=0.07)

# ---- Panel A: band-by-task heatmap (rows = task_kind, cols = 20 EEG features)
ax_a = fig.add_subplot(gs[0, :])
mat = activation.to_numpy()
vmax = float(np.nanmax(np.abs(mat)))
im = ax_a.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
ax_a.set_xticks(range(activation.shape[1]))
ax_a.set_xticklabels([c.replace('_z', '') for c in activation.columns], rotation=45, ha='right', fontsize=8)
ax_a.set_yticks(range(activation.shape[0]))
ax_a.set_yticklabels(activation.index, fontsize=10)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        if not np.isnan(v):
            ax_a.text(j, i, f'{v:+.1f}', ha='center', va='center', fontsize=6,
                      color='white' if abs(v) > vmax * 0.55 else '0.15')

# Pre-registration borders
feature_to_col = {c.replace('_z', ''): j for j, c in enumerate(activation.columns)}
task_to_row = {k: i for i, k in enumerate(activation.index)}
hyp_color = {'up': '#0b6e3b', 'down': '#a23b3b'}
for task_kind, feats, direction in PRE_REG:
    if task_kind not in task_to_row:
        continue
    i = task_to_row[task_kind]
    for f in feats:
        j = feature_to_col.get(f)
        if j is None:
            continue
        ax_a.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9,
                                      fill=False, ec=hyp_color[direction], lw=1.6))
ax_a.set_title('A. Band-by-task activation (cohort-mean z-score). '
               'Green border = pre-registered up; red border = pre-registered down.',
               loc='left', fontsize=11, weight='bold')
cb_a = fig.colorbar(im, ax=ax_a, pad=0.01, fraction=0.025)
cb_a.set_label('cohort-mean z-score')

# ---- Panel B (left): violin of boundary distances by transition_kind
ax_b = fig.add_subplot(gs[1, 0])
order = ['first', 'same_type', 'different_type']
data_b = [boundary.loc[boundary['transition_kind'] == k, 'distance'].dropna().to_numpy()
          for k in order if k in boundary['transition_kind'].unique()]
labels_b = [k for k in order if k in boundary['transition_kind'].unique()]
parts = ax_b.violinplot(data_b, showmedians=True, widths=0.85)
for body, color in zip(parts['bodies'], ['#a0aec0', '#4a7c59', '#b03a2e']):
    body.set_facecolor(color); body.set_alpha(0.55); body.set_edgecolor('0.2')
ax_b.set_xticks(range(1, len(labels_b) + 1))
ax_b.set_xticklabels(labels_b, fontsize=10)
ax_b.set_ylabel('L2 distance (23-feature state vector)')
ax_b.axhspan(null_p50, null_p95, color='0.7', alpha=0.35,
             label=f'within-task null IQR-95\\n(median {null_p50:.2f}, p95 {null_p95:.2f})')
ax_b.axhline(null_p95, color='0.3', ls='--', lw=0.8)
ax_b.set_title('B. Boundary cost-of-change vs within-task null', loc='left', fontsize=11, weight='bold')
ax_b.legend(loc='upper right', fontsize=8)

# ---- Panel B (right): null vs boundary CDF
ax_b2 = fig.add_subplot(gs[1, 1])
def cdf(arr):
    arr = np.sort(arr[~np.isnan(arr)])
    return arr, np.arange(1, len(arr) + 1) / len(arr)
xn, yn = cdf(null['distance'].to_numpy())
ax_b2.plot(xn, yn, color='0.5', lw=1.6, label=f'within-task null (n={len(xn):,})')
for k, color in zip(labels_b, ['#a0aec0', '#4a7c59', '#b03a2e']):
    arr = boundary.loc[boundary['transition_kind'] == k, 'distance'].to_numpy()
    xb, yb = cdf(arr)
    ax_b2.plot(xb, yb, color=color, lw=1.5, label=f'boundaries: {k} (n={len(xb)})')
ax_b2.set_xlabel('L2 distance')
ax_b2.set_ylabel('cumulative fraction')
ax_b2.set_title('CDFs (right of null = real reorganisation)', fontsize=10)
ax_b2.legend(fontsize=8, loc='lower right')

# ---- Panel C: AR(1) density per modality group
ax_c = fig.add_subplot(gs[2, :])
group_order = ['Alpha_frontal', 'Beta_frontal', 'Theta_frontal', 'EDA', 'BVP', 'Temperature']
group_palette = {
    'Alpha_frontal': '#2b6cb0', 'Beta_frontal': '#c26d7a', 'Theta_frontal': '#5b8c5a',
    'EDA': '#d97706', 'BVP': '#7c3aed', 'Temperature': '#0f766e',
}
present_groups = [g for g in group_order if g in group_means['group'].unique()]
bins = np.linspace(-0.2, 1.0, 25)
for g in present_groups:
    arr = group_means.loc[group_means['group'] == g, 'ar1'].dropna().to_numpy()
    if len(arr) < 3:
        continue
    counts, edges = np.histogram(arr, bins=bins, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    ax_c.plot(centers, counts, color=group_palette[g], lw=1.6,
              label=f'{g} (n={len(arr)}, median={np.median(arr):.2f})')
    ax_c.fill_between(centers, 0, counts, color=group_palette[g], alpha=0.12)
ax_c.axvline(0.0, color='0.3', lw=0.8, ls='--')
ax_c.axvline(1.0, color='0.3', lw=0.8, ls='--')
ax_c.set_xlabel('lag-1 autocorrelation (per subject, group-mean)')
ax_c.set_ylabel('density across subjects')
ax_c.set_title('C. Emotional-inertia operationalisation (Kuppens et al. 2010, applied at 1 Hz)',
               loc='left', fontsize=11, weight='bold')
ax_c.legend(fontsize=8, ncol=3, loc='upper left')

fig.suptitle('F3 — Preliminary transition cost on the 23-feature multimodal state vector',
             fontsize=13)
save_figure(fig, FIGURES_DIR / 'F3_preliminary_transition_cost.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 7. Iteration gate — what gets built next

Read the three panels together. The decision rule below is what closes this
notebook; it is also what is committed to in the project plan
(`.cursor/plans/full_npfc_pipeline_f902ab1e.plan.md`, "Iteration gate" section).

**Branch A — boundaries are abrupt and bands separate cleanly by task.**
- Panel B: `different_type` violin sits clearly above the within-task null 95th
  percentile, and `same_type` sits closer to the null.
- Panel A: a substantial fraction of pre-registered cells (green/red borders)
  point in the predicted direction.
- Then build the task-specific notebooks (math / writing / meditation, in that
  order of expected payoff). They become candidates for F4, F5, F6.

**Branch B — boundaries overlap the within-task null and lag-1 is high.**
- Panel B: `different_type` distances are inside the null band.
- Panel C: density of group-mean AR(1) is concentrated near 1.0 across
  modalities (especially the EEG frontal groups).
- Then build an unsupervised change-point notebook (Cabrieto 2017 KCP) on the
  20-feature EEG matrix without facial features, and compare detected
  change-points to the canonical boundary schedule post-hoc.

**Mixed outcome.** If panel A looks clean but panel B does not (bands move with
task but the boundary itself is gradual), that is also informative — it argues
for a continuous-state interpretation with task-coloured drift, and the next
notebook should be a duration-aware adaptation curve rather than either branch
above.

**What this notebook does NOT claim.**
- No causal inference; the protocol is fixed-order, so task type and protocol
  position are confounded. We can quantify boundary effects but cannot attribute
  them to the task content vs. the position.
- The within-task null is built by random shuffling and assumes within-task
  stationarity, which is itself an assumption that the AR(1) panel gently tests.
- Facial probabilities are deliberately excluded after nb02; they remain
  available as covariates if a downstream notebook wants them.
"""),
]

if __name__ == "__main__":
    out = build_notebook("03_preliminary_transition_cost.ipynb", CELLS)
    print(f"wrote {out}")
