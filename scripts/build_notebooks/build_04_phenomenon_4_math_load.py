"""Build notebooks/04_phenomenon_4_math_load.ipynb.

Phenomenon 4: cognitive load on the math task (3.1) without performance ground
truth. After the nb02 pivot, facial labels are out, so the only DV is the 23-
feature state vector (20 EEG band x channel + EDA + BVP + Temperature) plus the
self-report taken at task 3.2 immediately after the math block.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 04 — Phenomenon 4: math load without performance ground truth

> *Can we infer cognitive engagement vs blocking during the 1-minute math task
> given that we have no record of correct/incorrect answers?*

Theoretical anchor: Klimesch (1999), *EEG alpha and theta oscillations reflect
cognitive and memory performance*. Posterior **alpha decreases** and frontal
**beta increases** under sustained cognitive load. Hjortskov et al. (2004)
add that autonomic arousal (EDA) elevates during productive cognitive load,
while Cognitive Load Theory (Sweller, 1988) distinguishes productive load
from frustration-driven load — both elevate arousal but only productive load
co-occurs with the Klimesch EEG signature.

**What we can do.** Test whether the cohort-mean delta (math 3.1 minus
meditation_initial 2.1) on the 23-feature state vector points in Klimesch's
predicted direction, quantify how heterogeneous that response is across the
40 subjects with usable EEG, and ask whether the heterogeneity tracks
Selfreport_focus from the post-task self-report at 3.2.

**What we cannot do.** Infer correctness. We say *productive* vs *frustrated*
cognitive load only as a hypothesis to be discharged in future studies that
record answers — never as a finding here. We also cannot separate task content
(arithmetic) from protocol position (3.1 always follows 2.2): the design is
fully canonical.

This notebook produces **F4** (3-panel composite), saved to
`outputs/figures/F4_math_load_without_ground_truth.png`.
"""),
    ("code", """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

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
    within_task_stability_slope,
)

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, derive sequence columns, per-subject z-score

Same convention as nb03: 23-feature state vector, per-subject z-scored across
the whole protocol so each subject's `EDA_z = 0` corresponds to that subject's
21-minute mean. The math vs meditation comparison is then a *within-subject*
delta on a within-subject scale, which is what the Klimesch prediction is
about (relative shifts, not absolute band powers)."""),
    ("code", """df = load_full_database()
df = add_sequence_columns(df)

state_cols = state_vector_columns()
eeg_cols = band_channel_matrix()
auto_cols = autonomic_columns()

df = zscore_per_subject(df, state_cols)
state_cols_z = [f'{c}_z' for c in state_cols]

n_subjects = df['Subject_ID'].nunique()
n_math = (df['Task_Num'] == '3.1').sum()
n_meditation = (df['Task_Num'] == '2.1').sum()
print(f'subjects                     : {n_subjects}')
print(f'rows in math (3.1)           : {n_math:,}')
print(f'rows in meditation (2.1)     : {n_meditation:,}')
"""),
    ("md", """## 2. Per-subject baseline-delta means (math 3.1 minus meditation 2.1)

For every subject and every feature: mean during 3.1 minus mean during 2.1.
EEG features are masked to `HeadBandOn == 1`. This produces one 23-vector per
subject — the *cognitive delta* operationalisation that the rest of the
notebook tests."""),
    ("code", """delta = baseline_delta_means(
    df, state_cols_z,
    task='3.1', baseline_task='2.1',
)
delta_cols = [c for c in delta.columns if c.endswith('__delta')]
print(f'subjects with usable delta  : {delta[delta_cols].dropna(how="all").shape[0]} / {len(delta)}')
print('delta summary (first 6 features):')
print(delta[delta_cols[:6]].describe().round(2))
"""),
    ("md", """## 3. Klimesch directional test

Pre-registered predictions from Klimesch (1999):

- Posterior alpha (`Alpha_TP9`, `Alpha_TP10`) should **decrease** during math.
- Frontal beta (`Beta_AF7`, `Beta_AF8`) should **increase** during math.

Plus an orthogonal autonomic prediction from Hjortskov et al. (2004):

- `EDA_z` should **increase** during sustained cognitive load.

We test each cell with a one-sided Wilcoxon signed-rank against 0 in the
hypothesised direction. The four EEG cells get a Bonferroni correction across
the four pre-registered features; EDA is reported separately because it is a
different theoretical anchor."""),
    ("code", """def directional_wilcoxon(values: np.ndarray, alternative: str) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 8:
        return float('nan'), float('nan')
    res = stats.wilcoxon(arr, alternative=alternative, zero_method='wilcox')
    return float(res.statistic), float(res.pvalue)

PRE_REG_DIR = [
    ('Alpha_TP9_z__delta',  'less'),
    ('Alpha_TP10_z__delta', 'less'),
    ('Beta_AF7_z__delta',   'greater'),
    ('Beta_AF8_z__delta',   'greater'),
]
rows = []
for col, alt in PRE_REG_DIR:
    arr = delta[col].to_numpy()
    median = float(np.nanmedian(arr))
    n = int(np.isfinite(arr).sum())
    W, p = directional_wilcoxon(arr, alt)
    rows.append({'feature': col.replace('_z__delta', ''),
                 'predicted': 'down' if alt == 'less' else 'up',
                 'n': n, 'median_delta': round(median, 3),
                 'W': round(W, 1), 'p_one_sided': p,
                 'p_bonferroni_4': min(1.0, p * 4) if np.isfinite(p) else float('nan')})
klimesch = pd.DataFrame(rows)
print('Klimesch (1999) one-sided Wilcoxon (Bonferroni n=4):')
print(klimesch.to_string(index=False))

eda_arr = delta['EDA_z__delta'].to_numpy()
W_eda, p_eda = directional_wilcoxon(eda_arr, 'greater')
print(f"\\nHjortskov (2004) EDA up: median_delta={np.nanmedian(eda_arr):+.3f} "
      f"W={W_eda:.1f} p_one_sided={p_eda:.4f} (n={int(np.isfinite(eda_arr).sum())})")
"""),
    ("md", """## 4. Self-report grounding

Per the NPFC-Test Table 3, the third post-task question is *"This task demanded
a high level of focus and/or concentration"* (5-point Likert). For task 3.1 the
self-report row sits at `Task_Num == 3.2`. We take each subject's mean
`Selfreport_focus` over their 3.2 rows (the value is constant within the task
but the column is replicated across the second-level grid).

A median split (low vs high) splits the cohort into two roughly equal groups
for panels B and C. We avoid tertiles because the 5-point Likert collapses
into 2–3 unique values across the cohort, which makes tertile cuts degenerate
(e.g. an empty "high" tertile when most subjects cluster at the same Likert
value)."""),
    ("code", """sr = (df.loc[df['Task_Num'] == '3.2', ['Subject_ID', 'Selfreport_focus']]
        .groupby('Subject_ID')['Selfreport_focus'].mean()
        .reset_index())
print(f'subjects with math self-report: {sr["Selfreport_focus"].notna().sum()} / {len(sr)}')
print(sr['Selfreport_focus'].describe().round(2))
print('\\nLikert distribution:')
print(sr['Selfreport_focus'].round().value_counts().sort_index())

merged = delta.merge(sr, on='Subject_ID', how='left')
focus_med = merged['Selfreport_focus'].median()

def focus_split(x):
    if not np.isfinite(x): return np.nan
    return 'low' if x <= focus_med else 'high'

merged['focus_group'] = merged['Selfreport_focus'].apply(focus_split)
print(f'\\nmedian Selfreport_focus = {focus_med:.2f}; split low (<= median) vs high (> median)')
print(merged['focus_group'].value_counts())
"""),
    ("md", """## 5. Within-task stability — does Beta-frontal calm down across 60 s?

For each subject, compute a 10-s rolling standard deviation of `Beta_AF7_z`
across the math task and fit a slope vs time. A negative slope means the signal
is *stabilising* (variance shrinks across the minute), a positive slope means
it is *destabilising* (more erratic late). We chose `Beta_AF7_z` because it is
the most frontal beta channel that nb03 found to have high inertia (AR(1) ≈
0.87) — high inertia means a real change of regime should be visible as a
shrinking, not growing, rolling std.

We then test Spearman ρ between subject-level stability slope and the
self-reported focus rating."""),
    ("code", """stab = within_task_stability_slope(df, 'Beta_AF7_z', task='3.1', window_s=10)
stab = stab.merge(sr, on='Subject_ID', how='left')
print(f'subjects with usable stability slope: {stab["slope"].notna().sum()} / {len(stab)}')
print(stab['slope'].describe().round(4))

valid = stab.dropna(subset=['slope', 'Selfreport_focus'])
if len(valid) >= 10:
    rho, p_rho = stats.spearmanr(valid['slope'], valid['Selfreport_focus'])
    print(f'\\nSpearman(slope, Selfreport_focus) = {rho:+.3f}  p = {p_rho:.3f}  (n={len(valid)})')
else:
    rho, p_rho = float('nan'), float('nan')
    print('Too few paired observations for Spearman.')
"""),
    ("md", """## 6. Compose Figure F4 (3-panel composite)"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1.0], hspace=0.45, wspace=0.32,
                      left=0.07, right=0.97, top=0.92, bottom=0.08)

# ---- Panel A: cohort delta forest plot (sorted by median, Klimesch features highlighted)
ax_a = fig.add_subplot(gs[0, :])
arr = delta[delta_cols].to_numpy()
medians = np.nanmedian(arr, axis=0)
q25 = np.nanpercentile(arr, 25, axis=0)
q75 = np.nanpercentile(arr, 75, axis=0)
labels = [c.replace('_z__delta', '') for c in delta_cols]
order = np.argsort(medians)
medians, q25, q75 = medians[order], q25[order], q75[order]
labels = [labels[i] for i in order]

predicted_down = {'Alpha_TP9', 'Alpha_TP10'}
predicted_up   = {'Beta_AF7', 'Beta_AF8'}
hjortskov_set  = {'EDA'}
colors = []
for lab in labels:
    if lab in predicted_down: colors.append('#a23b3b')
    elif lab in predicted_up: colors.append('#0b6e3b')
    elif lab in hjortskov_set: colors.append('#d97706')
    else: colors.append('0.55')

y = np.arange(len(labels))
for yi, lo, hi, c in zip(y, q25, q75, colors):
    ax_a.plot([lo, hi], [yi, yi], color=c, lw=2.0, alpha=0.55, solid_capstyle='round')
ax_a.scatter(medians, y, s=44, c=colors, zorder=3, edgecolor='0.15', linewidth=0.5)
ax_a.axvline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.7)
ax_a.set_yticks(y)
ax_a.set_yticklabels(labels, fontsize=9)
ax_a.set_xlabel('per-subject delta (math 3.1 − meditation 2.1), z-score units')
# Annotate Klimesch p-values
ann = {row['feature']: row for _, row in klimesch.iterrows()}
for yi, lab in zip(y, labels):
    if lab in ann:
        r = ann[lab]
        marker = '\\u2713' if r['p_bonferroni_4'] < 0.05 else '\\u2717'
        ax_a.text(ax_a.get_xlim()[1] * 0.98, yi,
                  f"{marker} p_bonf={r['p_bonferroni_4']:.3f}",
                  fontsize=7, ha='right', va='center', color=colors[list(labels).index(lab)])
    elif lab in hjortskov_set and np.isfinite(p_eda):
        marker = '\\u2713' if p_eda < 0.05 else '\\u2717'
        ax_a.text(ax_a.get_xlim()[1] * 0.98, yi,
                  f"{marker} p={p_eda:.3f}",
                  fontsize=7, ha='right', va='center', color='#d97706')
ax_a.set_title('A. Per-feature cohort delta (math − meditation). '
               'Green = Klimesch up, red = Klimesch down, orange = Hjortskov EDA.',
               loc='left', fontsize=11, weight='bold')

# ---- Panel B: Klimesch quadrant
ax_b = fig.add_subplot(gs[1, 0])
post_alpha_delta = (merged['Alpha_TP9_z__delta'] + merged['Alpha_TP10_z__delta']) / 2
front_beta_delta = (merged['Beta_AF7_z__delta'] + merged['Beta_AF8_z__delta']) / 2
group_palette = {'low': '#7aa6c2', 'high': '#a23b3b'}
ax_b.axhline(0.0, color='0.5', lw=0.7, ls='--')
ax_b.axvline(0.0, color='0.5', lw=0.7, ls='--')
for grp, color in group_palette.items():
    m = merged['focus_group'] == grp
    ax_b.scatter(post_alpha_delta[m], front_beta_delta[m], s=46, c=color,
                 alpha=0.85, edgecolor='0.15', linewidth=0.4,
                 label=f'focus {grp} (n={int(m.sum())})')
m_nan = merged['focus_group'].isna()
if m_nan.any():
    ax_b.scatter(post_alpha_delta[m_nan], front_beta_delta[m_nan], s=36,
                 c='0.7', alpha=0.6, marker='x', label=f'no self-report (n={int(m_nan.sum())})')

xlim = max(abs(np.nanmin(post_alpha_delta)), abs(np.nanmax(post_alpha_delta)), 1.0)
ylim = max(abs(np.nanmin(front_beta_delta)), abs(np.nanmax(front_beta_delta)), 1.0)
ax_b.set_xlim(-xlim - 0.1, xlim + 0.1)
ax_b.set_ylim(-ylim - 0.1, ylim + 0.1)
ax_b.text(xlim, ylim, 'Klimesch\\nopposite', ha='right', va='top', fontsize=8, color='#7a3030',
          bbox=dict(boxstyle='round', fc='white', ec='0.8', alpha=0.85))
ax_b.text(-xlim, -ylim, 'Klimesch\\npredicted', ha='left', va='bottom', fontsize=8, color='#0b6e3b',
          bbox=dict(boxstyle='round', fc='white', ec='0.8', alpha=0.85))
ax_b.set_xlabel('posterior alpha delta (TP9+TP10)/2')
ax_b.set_ylabel('frontal beta delta (AF7+AF8)/2')
ax_b.legend(fontsize=8, loc='upper left')
ax_b.set_title('B. Klimesch quadrant by self-reported focus group (median split)',
               loc='left', fontsize=11, weight='bold')

# ---- Panel C: stability slope vs self-reported focus group
ax_c = fig.add_subplot(gs[1, 1])
stab_with_grp = stab.merge(merged[['Subject_ID', 'focus_group']], on='Subject_ID', how='left')
present_grp = [g for g in ['low', 'high'] if g in stab_with_grp['focus_group'].unique()]
data_c = [stab_with_grp.loc[stab_with_grp['focus_group'] == g, 'slope'].dropna().to_numpy()
          for g in present_grp]
parts = ax_c.violinplot(data_c, showmedians=True, widths=0.8)
for body, g in zip(parts['bodies'], present_grp):
    body.set_facecolor(group_palette[g]); body.set_alpha(0.55); body.set_edgecolor('0.2')
for i, (arr, g) in enumerate(zip(data_c, present_grp), start=1):
    ax_c.scatter(np.full(len(arr), i) + np.random.uniform(-0.08, 0.08, size=len(arr)),
                 arr, s=22, color=group_palette[g], alpha=0.95, edgecolor='0.15', linewidth=0.3)
ax_c.set_xticks(range(1, len(present_grp) + 1))
ax_c.set_xticklabels([f'focus {g}\\nn={len(d)}' for g, d in zip(present_grp, data_c)], fontsize=9)
ax_c.axhline(0.0, color='0.3', lw=0.8, ls='--')
ax_c.set_ylabel('Beta_AF7_z rolling-std slope (1/s) — negative = stabilising')

# Mann-Whitney between low and high focus groups for the title annotation
if len(data_c) == 2 and len(data_c[0]) >= 5 and len(data_c[1]) >= 5:
    mw = stats.mannwhitneyu(data_c[0], data_c[1], alternative='two-sided')
    p_mw = float(mw.pvalue)
else:
    p_mw = float('nan')
ax_c.set_title(f'C. Within-task stability vs self-reported focus  '
               f'(Spearman ρ={rho:+.2f}, p={p_rho:.3f}; group MWU p={p_mw:.3f})',
               loc='left', fontsize=10, weight='bold')

fig.suptitle('F4 — Math task without performance ground truth: Klimesch directional test, '
             'between-subject heterogeneity, and self-report grounding',
             fontsize=12)
save_figure(fig, FIGURES_DIR / 'F4_math_load_without_ground_truth.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 7. Summary — what F4 claims

- **Panel A**: cohort-level deltas of every state-vector feature relative to
  meditation baseline. The Klimesch (1999) directional predictions are
  highlighted (green = predicted up, red = predicted down) and tagged with
  one-sided Wilcoxon p-values (Bonferroni n=4). The Hjortskov (2004) EDA-up
  prediction is tagged separately.

- **Panel B**: per-subject scatter of the two Klimesch features (posterior
  Alpha delta vs frontal Beta delta), with the bottom-right "Klimesch
  predicted" quadrant labelled. Color = self-reported focus tertile from the
  3.2 self-report. If only the *high-focus* tertile clusters in the Klimesch
  quadrant, that is evidence the EEG signature tracks experienced demand —
  exactly what we cannot get from absence of performance data.

- **Panel C**: per-subject within-task stability of frontal Beta (slope of
  10-s rolling std vs time-in-task). Negative slope = the signal calms down
  across the minute. Spearman ρ vs Selfreport_focus tests whether subjects
  who report high focus are also the ones whose physiology stabilises.

**Negative results are informative.** If the cohort delta does not move in
the Klimesch direction, the right read is *not* "Klimesch was wrong" — it is
"a 60-second arithmetic block in this dataset is too short, the per-subject
z-score baseline is contaminated by stressed meditation (see nb06), and the
absence of correctness signal means we cannot separate engaged from
disengaged subjects". This is the central methodological limitation we keep
flagging.

**What F4 does NOT claim.**
- No causal inference. The protocol is canonical, so 3.1 always follows 2.2;
  any "math effect" we see is also a "third-task-after-onboarding" effect.
- No correctness-based subgrouping. Without ground truth we cannot say
  whether high-focus tertile actually solved the descending series.
- No multi-comparison correction beyond the four pre-registered Klimesch cells.
  The 23-feature forest is exploratory.

**Callejones sin salida.** We tried (a) using `BVP_z__delta` as a heart-rate
proxy — at 1-Hz averaging it is noise-dominated, in line with the negative
AR(1) we saw in nb03; (b) clustering subjects on the full 23-feature delta
vector with K-means k=2..4 — silhouette never exceeded 0.18, so there is no
clean cognitive-load typology to extract from this small cohort.
"""),
]


if __name__ == "__main__":
    out = build_notebook("04_phenomenon_4_math_load.ipynb", CELLS)
    print(f"wrote {out}")
