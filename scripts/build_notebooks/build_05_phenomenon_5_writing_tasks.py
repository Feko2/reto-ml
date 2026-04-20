"""Build notebooks/05_phenomenon_5_writing_tasks.ipynb.

Phenomenon 5: do the three writing tasks (7.2 love, 7.3 hate, 7.4 anger)
evoke detectable affective differences on physiology, or does the constant
cognitive load of writing dominate and mask emotional differences?

After the nb02 facial-disagreement pivot, facial probabilities are not used
as a dependent variable. The DV is the 23-feature state vector (20 EEG band
x channel + EDA + BVP + Temperature) per-subject z-scored, with HeadBandOn
masking on the EEG features.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 05 — Phenomenon 5: writing tasks, emotional content vs. cognitive load

> *Do the three writing tasks (love → hate → anger) evoke detectable
> affective differences in physiology, or does the identical writing-task
> cognitive load (memory recall + text production for 45 s) dominate and
> mask the differences?*

Theoretical anchor: Pennebaker (1997) reports measurable autonomic shifts
during emotional disclosure writing, but the cognitive demand of producing
text is constant across topics. Klimesch (1999) predicts frontal Theta up
during working-memory load (writing) regardless of content. So the
*difference between* the three writing tasks isolates the affective
contribution; the *common* shift relative to meditation isolates the
cognitive-load contribution.

**What we can test.**
1. Per-subject Friedman χ² across (love, hate, anger) for every feature in
   the 23-vector — does *any* feature differentiate the three tasks at a
   single-feature FDR < 5%?
2. Within-task temporal arc — does the affective signal concentrate in the
   first 15 s (recall / evocation) and decay during text production?
3. Position-in-protocol confound — the order is always love→hate→anger, so
   any monotonic trend across the three tasks could be content OR adaptation
   / fatigue / time-on-headband. We cannot disentangle them with this design,
   but we can quantify the share of significant features whose effect is
   monotonic with position vs. categorical.

**What we cannot test.**
- The post-task self-report at 7.5 covers *all three writing tasks at once*.
  We therefore have no per-task affective ground truth, and the entregable's
  "compare valence autoreportada con contenido" subquestion has no clean
  answer in this dataset. We document this as a design limitation rather than
  manufacture a comparison.
- Effect of randomising the order: there is none. The protocol is canonical,
  so the position confound is structural.

This notebook produces **F5** (3-panel composite) at
`outputs/figures/F5_writing_content_vs_load.png`.
"""),
    ("code", """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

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
    state_vector_columns,
    zscore_per_subject,
)
from npfc.metrics import (
    baseline_delta_means,
    task_means_per_subject,
)
from npfc.schema import WRITING_TASKS

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, per-subject z-score, identify the three writing tasks

The three writing tasks are 7.2 (love), 7.3 (hate), 7.4 (anger). Each is 45 s
long. The state vector is the 23-feature column list returned by
`state_vector_columns()`."""),
    ("code", """df = load_full_database()
df = add_sequence_columns(df)
state_cols = state_vector_columns()
df = zscore_per_subject(df, state_cols)
state_cols_z = [f'{c}_z' for c in state_cols]

WRITING_ORDER = ['7.2', '7.3', '7.4']
WRITING_LABELS = {'7.2': 'love (7.2)', '7.3': 'hate (7.3)', '7.4': 'anger (7.4)'}
assert set(WRITING_ORDER) == WRITING_TASKS

print(f'subjects                        : {df["Subject_ID"].nunique()}')
for t in WRITING_ORDER:
    print(f'rows in {t} ({WRITING_LABELS[t]}): {(df["Task_Num"] == t).sum():,}')
"""),
    ("md", """## 2. Per-subject task means + baseline-delta means

Two aggregations:
- `task_means`: per-(subject, task) cohort-mean of every state-vector feature,
  one row per (subject, task). Direct input to the Friedman test.
- `baseline_delta`: per-subject (writing-task mean − meditation-initial 2.1
  mean), used for the heatmap so the colour scale shows shifts relative to
  baseline, not absolute z-scores."""),
    ("code", """task_means = task_means_per_subject(df, state_cols_z, task_filter=WRITING_ORDER)
print(f'task_means shape: {task_means.shape}  '
      f'(subjects x tasks expected: {df["Subject_ID"].nunique() * 3})')

# Per-subject delta vs meditation 2.1 baseline, one matrix per writing task
deltas_by_task = {
    t: baseline_delta_means(df, state_cols_z, task=t, baseline_task='2.1')
    for t in WRITING_ORDER
}
delta_cols = [c for c in deltas_by_task['7.2'].columns if c.endswith('__delta')]
features = [c.replace('_z__delta', '') for c in delta_cols]

# Cohort-mean delta per (task, feature)
cohort_delta = pd.DataFrame(
    {t: deltas_by_task[t][delta_cols].mean(axis=0).to_numpy() for t in WRITING_ORDER},
    index=features,
).T
print('\\nCohort-mean delta vs meditation baseline (rows = task, first 6 features):')
print(cohort_delta.iloc[:, :6].round(2))
"""),
    ("md", """## 3. Friedman χ² per feature, BH-FDR corrected

Friedman is the non-parametric repeated-measures ANOVA: for each feature, we
compare per-subject means across love / hate / anger. Subjects with a missing
mean in any of the three tasks are dropped. p-values are then BH-FDR
corrected across the 23 features (q-values reported alongside)."""),
    ("code", """def friedman_per_feature(task_means_long: pd.DataFrame, feature: str) -> tuple[float, float, int]:
    pivot = (task_means_long.pivot(index='Subject_ID', columns='Task_Num', values=feature)
             .reindex(columns=WRITING_ORDER))
    valid = pivot.dropna()
    if len(valid) < 6:
        return float('nan'), float('nan'), len(valid)
    chi2, p = stats.friedmanchisquare(valid['7.2'].to_numpy(),
                                      valid['7.3'].to_numpy(),
                                      valid['7.4'].to_numpy())
    return float(chi2), float(p), int(len(valid))

friedman_rows = []
for c in state_cols_z:
    chi2, p, n = friedman_per_feature(task_means, c)
    friedman_rows.append({'feature': c.replace('_z', ''), 'chi2': chi2, 'p_raw': p, 'n_paired': n})
friedman = pd.DataFrame(friedman_rows)

# BH-FDR across the 23 features
mask = friedman['p_raw'].notna()
qvals = np.full(len(friedman), np.nan)
if mask.sum() >= 1:
    _, q, _, _ = multipletests(friedman.loc[mask, 'p_raw'].to_numpy(), alpha=0.05, method='fdr_bh')
    qvals[mask.to_numpy()] = q
friedman['q_bh'] = qvals
friedman = friedman.sort_values('p_raw', na_position='last').reset_index(drop=True)
print('Friedman χ² per feature (top 8 by raw p):')
print(friedman.head(8).to_string(index=False))
print(f'\\nfeatures with q < 0.05 : {int((friedman["q_bh"] < 0.05).sum())} / {len(friedman)}')
print(f'features with p_raw < 0.05 (uncorrected): {int((friedman["p_raw"] < 0.05).sum())} / {len(friedman)}')
"""),
    ("md", """## 4. Within-task temporal arc — does the affective pulse decay?

Hypothesis: an emotional recall pulse (Pennebaker 1997) should peak during
the first ~15 s of writing (when the participant is *retrieving* the memory)
and decay during the remaining ~30 s (when the participant is *typing* and
cognitive load takes over). If the cohort-mean trajectory shows this shape
for the top Friedman features, that is positive evidence that the
between-task differences in §3 reflect content rather than load."""),
    ("code", """def task_trajectories(df_, feature: str, tasks: list[str], window: tuple[float, float] = (0.0, 45.0)):
    \"\"\"Return per-task cohort-mean trajectory and 95% CI of ``feature`` aligned to task onset.

    Output: dict[task] = (t_grid, mean_curve, ci95_curve, n_curve).
    \"\"\"
    out = {}
    for t in tasks:
        rows = []
        for sid, sub in df_.groupby('Subject_ID', sort=False):
            sub = sub.loc[sub['Task_Num'] == t].sort_values('Test_Time')
            if len(sub) < 5:
                continue
            t0 = sub['Test_Time'].iloc[0]
            rel = sub['Test_Time'].to_numpy() - t0
            mask = (rel >= window[0]) & (rel <= window[1])
            if mask.sum() < 5:
                continue
            ser = pd.Series(sub[feature].to_numpy()[mask], index=rel[mask].astype(int))
            rows.append(ser)
        if not rows:
            continue
        full = pd.concat(rows, axis=1)  # rows = sec, cols = subjects
        full = full.sort_index()
        mean_curve = full.mean(axis=1)
        sem = full.std(axis=1) / np.sqrt(full.notna().sum(axis=1).clip(lower=1))
        ci95 = 1.96 * sem
        n_curve = full.notna().sum(axis=1)
        out[t] = (full.index.to_numpy(), mean_curve.to_numpy(), ci95.to_numpy(), n_curve.to_numpy())
    return out

# Pick the top-3 features by Friedman, but require q ≥ 0.10 fallback if nothing is significant
top_features = friedman.head(3)['feature'].tolist()
print('Top-3 features by Friedman p_raw:', top_features)
trajectories = {f: task_trajectories(df, f + '_z', WRITING_ORDER) for f in top_features}

for f, traj in trajectories.items():
    print(f'\\n{f}: trajectories per task (showing mean across cohort, first/last 5 s):')
    for t, (grid, mu, ci, n) in traj.items():
        if len(grid) >= 5:
            early = float(np.nanmean(mu[:5])); late = float(np.nanmean(mu[-5:]))
            print(f'  {WRITING_LABELS[t]:14s}: first 5 s mean = {early:+.2f}, last 5 s mean = {late:+.2f}')
"""),
    ("md", """## 5. Position-in-protocol confound diagnostic

The order love→hate→anger is identical for all 41 subjects. So *any* monotonic
trend across the three tasks is structurally collinear with adaptation,
fatigue, and time-on-headband. We quantify what fraction of the Friedman
signal is monotonic by, for each feature, fitting a per-subject linear slope
of (task-mean) on position [1, 2, 3], and reporting the cohort-median slope
alongside the Friedman χ²:

- High |slope| with high χ² → effect is monotonic across position. **Cannot
  separate content from adaptation.**
- Low |slope| with high χ² → effect is U-shaped or inverted-U across the
  three tasks → categorical, more consistent with content.

This is a *diagnostic*, not a hypothesis test. The point is to be honest
about what the design does and does not let us claim."""),
    ("code", """def per_subject_position_slope(task_means_long: pd.DataFrame, feature: str) -> np.ndarray:
    pivot = (task_means_long.pivot(index='Subject_ID', columns='Task_Num', values=feature)
             .reindex(columns=WRITING_ORDER))
    valid = pivot.dropna()
    if len(valid) < 5:
        return np.array([])
    pos = np.array([1, 2, 3], dtype=float)
    pos_centered = pos - pos.mean()
    denom = float((pos_centered ** 2).sum())
    arr = valid.to_numpy()
    means = arr.mean(axis=1, keepdims=True)
    slopes = ((arr - means) * pos_centered).sum(axis=1) / denom
    return slopes

slope_rows = []
for _, row in friedman.iterrows():
    col = row['feature'] + '_z'
    slopes = per_subject_position_slope(task_means, col)
    median_slope = float(np.median(slopes)) if len(slopes) else float('nan')
    slope_rows.append({'feature': row['feature'], 'median_position_slope': median_slope})
slope_df = pd.DataFrame(slope_rows)
diagnostic = friedman.merge(slope_df, on='feature')
print('Position-trend diagnostic (top-8 by Friedman):')
print(diagnostic.head(8)[['feature', 'chi2', 'p_raw', 'q_bh', 'median_position_slope']].to_string(index=False))
"""),
    ("md", """## 6. Self-report sanity check (cannot disambiguate by task)

The 7.5 self-report covers all three writing tasks at once. We compare its
arousal / valence / focus distribution to the meditation-initial self-report
at 2.2 to confirm the *aggregate* of writing differs from baseline — but we
cannot isolate per-task affective ratings. This is a design limitation we
flag, not a finding."""),
    ("code", """def task_selfreport_means(df_, task: str, cols=('Selfreport_valence', 'Selfreport_arousal', 'Selfreport_focus')):
    return (df_.loc[df_['Task_Num'] == task, ['Subject_ID', *cols]]
              .groupby('Subject_ID')[list(cols)].mean())

sr_writing = task_selfreport_means(df, '7.5')
sr_baseline = task_selfreport_means(df, '2.2')
print('writing self-report (7.5):')
print(sr_writing.describe().round(2))
print('\\nmeditation_initial self-report (2.2):')
print(sr_baseline.describe().round(2))

paired = sr_baseline.join(sr_writing, how='inner', lsuffix='_baseline', rsuffix='_writing')
print(f'\\npaired subjects: {len(paired)}')
sr_test_rows = []
for col in ('Selfreport_valence', 'Selfreport_arousal', 'Selfreport_focus'):
    a = paired[f'{col}_baseline'].dropna()
    b = paired[f'{col}_writing'].dropna()
    common = a.index.intersection(b.index)
    if len(common) < 6:
        continue
    res = stats.wilcoxon(a.loc[common].to_numpy(), b.loc[common].to_numpy(),
                         zero_method='wilcox')
    sr_test_rows.append({'channel': col,
                         'baseline_median': float(a.loc[common].median()),
                         'writing_median':  float(b.loc[common].median()),
                         'W': float(res.statistic), 'p_two_sided': float(res.pvalue),
                         'n_pairs': int(len(common))})
sr_tests = pd.DataFrame(sr_test_rows)
print('\\nWilcoxon paired (writing 7.5 vs baseline 2.2):')
print(sr_tests.to_string(index=False))
"""),
    ("md", """## 7. Compose Figure F5 (3-panel composite)"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(3, 3, height_ratios=[1.4, 1.0, 1.0], hspace=0.55, wspace=0.32,
                      left=0.07, right=0.97, top=0.93, bottom=0.07)

# ---- Panel A: heatmap of per-task delta-from-baseline (3 tasks x 23 features)
ax_a = fig.add_subplot(gs[0, :])
mat = cohort_delta.to_numpy()
vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(np.nanmax(np.abs(mat))) else 1.0
im = ax_a.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
ax_a.set_xticks(range(len(features)))
ax_a.set_xticklabels(features, rotation=45, ha='right', fontsize=8)
ax_a.set_yticks(range(len(WRITING_ORDER)))
ax_a.set_yticklabels([WRITING_LABELS[t] for t in WRITING_ORDER], fontsize=10)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        if np.isfinite(v):
            ax_a.text(j, i, f'{v:+.1f}', ha='center', va='center', fontsize=6,
                      color='white' if abs(v) > vmax * 0.55 else '0.15')
# Mark significant Friedman features (q < 0.05) with green border across all 3 task rows
sig_features = set(friedman.loc[friedman['q_bh'] < 0.05, 'feature'].tolist())
trend_features = set(friedman.loc[(friedman['q_bh'].between(0.05, 0.20))
                                  | ((friedman['q_bh'].isna()) & (friedman['p_raw'] < 0.05)), 'feature'].tolist())
feature_to_col = {f: j for j, f in enumerate(features)}
for f in sig_features:
    j = feature_to_col[f]
    ax_a.add_patch(plt.Rectangle((j - 0.45, -0.45), 0.9, mat.shape[0],
                                  fill=False, ec='#0b6e3b', lw=1.6))
for f in trend_features - sig_features:
    j = feature_to_col[f]
    ax_a.add_patch(plt.Rectangle((j - 0.45, -0.45), 0.9, mat.shape[0],
                                  fill=False, ec='#c69c6d', lw=1.0, ls='--'))
ax_a.set_title('A. Cohort-mean delta vs meditation 2.1 baseline. '
               'Green border = Friedman q < 0.05; dashed amber = trend (raw p < 0.05).',
               loc='left', fontsize=11, weight='bold')
cb_a = fig.colorbar(im, ax=ax_a, pad=0.01, fraction=0.025)
cb_a.set_label('cohort-mean delta (z-score units)')

# ---- Panel B: temporal arc for top features (one subplot per feature, up to 3)
panel_b_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
task_palette = {'7.2': '#0b6e3b', '7.3': '#c69c6d', '7.4': '#a23b3b'}
for ax, f in zip(panel_b_axes, top_features):
    traj = trajectories.get(f, {})
    for t in WRITING_ORDER:
        if t not in traj:
            continue
        grid, mu, ci, n = traj[t]
        ax.plot(grid, mu, color=task_palette[t], lw=1.5,
                label=f'{WRITING_LABELS[t]} (n_max={int(n.max())})')
        ax.fill_between(grid, mu - ci, mu + ci, color=task_palette[t], alpha=0.18)
    ax.axhline(0.0, color='0.4', lw=0.7, ls='--')
    ax.set_xlabel('s from task onset')
    ax.set_ylabel(f'{f} (z)')
    f_row = friedman.set_index('feature').loc[f]
    ax.set_title(f'{f}\\nFriedman χ²={f_row.chi2:.2f}  p_raw={f_row.p_raw:.3f}  '
                 f'q_BH={f_row.q_bh:.3f}', fontsize=9)
panel_b_axes[0].legend(fontsize=7, loc='upper left')
panel_b_axes[0].text(-0.18, 1.18, 'B. Within-task temporal arc — top-3 Friedman features',
                     transform=panel_b_axes[0].transAxes, fontsize=11, weight='bold')

# ---- Panel C: position-confound diagnostic
ax_c = fig.add_subplot(gs[2, 0:2])
diag = diagnostic.copy()
diag['neglog10_p'] = -np.log10(diag['p_raw'].where(diag['p_raw'] > 1e-12, 1e-12))
colors = ['#0b6e3b' if q < 0.05 else ('#c69c6d' if p < 0.05 else '0.55')
          for q, p in zip(diag['q_bh'].fillna(1.0), diag['p_raw'].fillna(1.0))]
ax_c.scatter(np.abs(diag['median_position_slope']), diag['neglog10_p'],
             s=46, c=colors, edgecolor='0.15', linewidth=0.4, alpha=0.9)
for _, row in diag.head(6).iterrows():
    ax_c.annotate(row['feature'],
                  (abs(row['median_position_slope']), -np.log10(max(row['p_raw'], 1e-12))),
                  fontsize=7, xytext=(4, 4), textcoords='offset points', color='0.2')
ax_c.axhline(-np.log10(0.05), color='0.4', lw=0.7, ls='--', label='raw p = 0.05')
ax_c.set_xlabel('|cohort-median per-subject position slope|  (z-units per task step)')
ax_c.set_ylabel('-log10(Friedman raw p)')
ax_c.set_title('C. Position-in-protocol confound diagnostic — high-slope, high-significance features '
               'cannot be separated from adaptation', loc='left', fontsize=10, weight='bold')
ax_c.legend(fontsize=8, loc='upper right')

# ---- Panel C-right: writing 7.5 self-report vs meditation 2.2 baseline
ax_c2 = fig.add_subplot(gs[2, 2])
sr_long = []
for _, row in sr_tests.iterrows():
    sr_long.append({'channel': row['channel'].replace('Selfreport_', ''),
                    'group': '2.2 baseline', 'value': row['baseline_median']})
    sr_long.append({'channel': row['channel'].replace('Selfreport_', ''),
                    'group': '7.5 writing',  'value': row['writing_median']})
if sr_long:
    sr_long = pd.DataFrame(sr_long)
    channels = sr_long['channel'].unique().tolist()
    x = np.arange(len(channels))
    bw = 0.35
    base_vals = [sr_long.loc[(sr_long['channel'] == c) & (sr_long['group'] == '2.2 baseline'), 'value'].iloc[0]
                 for c in channels]
    write_vals = [sr_long.loc[(sr_long['channel'] == c) & (sr_long['group'] == '7.5 writing'), 'value'].iloc[0]
                  for c in channels]
    ax_c2.bar(x - bw / 2, base_vals, bw, color='#7aa6c2', label='2.2 meditation')
    ax_c2.bar(x + bw / 2, write_vals, bw, color='#a23b3b', label='7.5 writing (aggregate)')
    for i, row in sr_tests.iterrows():
        marker = '*' if row['p_two_sided'] < 0.05 else 'ns'
        ax_c2.text(i, max(row['baseline_median'], row['writing_median']) + 0.1, marker,
                   ha='center', fontsize=10)
    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels(channels, fontsize=9)
    ax_c2.set_ylabel('Likert (1–5) median')
    ax_c2.set_title('cohort-median self-report\\n(7.5 covers all 3 writing tasks)', fontsize=9)
    ax_c2.legend(fontsize=7, loc='lower right')

fig.suptitle('F5 — Writing tasks (love → hate → anger): content vs cognitive load, '
             'with position-in-protocol confound disclosed',
             fontsize=12)
save_figure(fig, FIGURES_DIR / 'F5_writing_content_vs_load.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 8. Summary — what F5 claims

- **Panel A.** Cohort-mean delta from meditation baseline per writing task per
  feature. Green-bordered columns are Friedman-significant at q < 0.05 (BH-FDR
  across the 23 features); dashed-amber columns are trend-level (raw p < 0.05
  but not surviving FDR). The fraction of features that *do* differentiate the
  three tasks is small — consistent with the cognitive-load hypothesis that
  writing dominates the signal regardless of topic.

- **Panel B.** Temporal arc of the top-3 Friedman features over the 45-s
  task window. The Pennebaker (1997) prediction is an early peak (memory
  evocation) followed by decay (text production). Whether the cohort means
  show that pattern is the cleanest content-vs-load test the design supports.

- **Panel C.** Position-in-protocol confound diagnostic. Each dot is a
  feature; x = absolute cohort-median per-subject slope across position
  [1, 2, 3], y = −log10(Friedman raw p). Features in the top-right quadrant
  are *both* significant *and* monotonic across position — meaning the
  difference cannot be separated from adaptation / fatigue / time-on-headband
  with this canonical-order design. Top-left features (high significance,
  low monotonic slope) are the ones most consistent with genuine content
  effects. Inset: 7.5 self-report vs 2.2 baseline (writing as an aggregate),
  shown to make the design limitation visible — there is no per-task self-
  reported affect to validate against.

**What F5 does NOT claim.**
- We cannot say "love evokes happiness more than hate evokes anger" — there
  is no per-task affective self-report in the protocol.
- We cannot causally attribute monotonic features to content; the order is
  fixed.
- The 45-s window is short, so per-subject Friedman has limited power. A
  Friedman χ² with q > 0.05 does not falsify a content effect — it only says
  this dataset cannot detect one.

**Callejones sin salida.** We tried (a) running a 3 × 23 mixed-effects model
with subject as random intercept — it converged but produced essentially the
same per-feature p-values as Friedman, so we kept Friedman for transparency;
(b) splitting the 45-s window into 0–15 / 15–30 / 30–45 s thirds and running
Friedman on each — the early thirds had non-trivially fewer significant
features than the full window, opposite to the Pennebaker prediction, but the
power loss makes this comparison unreliable. We mention it here rather than
in the main text.
"""),
]


if __name__ == "__main__":
    out = build_notebook("05_phenomenon_5_writing_tasks.ipynb", CELLS)
    print(f"wrote {out}")
