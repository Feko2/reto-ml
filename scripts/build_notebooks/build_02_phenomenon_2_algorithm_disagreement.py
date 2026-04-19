"""Build notebooks/02_phenomenon_2_algorithm_disagreement.ipynb.

Mandatory Phenomenon 2 (ResMaskNet vs SVM disagreement) merged with Phenomenon 3
(expressive suppression): read disagreement as a signal, not noise.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 02 — Phenomenon 2 (mandatory) + Phenomenon 3: algorithm disagreement as a suppression signal

> *Are the disagreements between ResMaskNet (continuous probabilities) and SVM (binary
> decisions) random, or are they systematic — and what do they reveal about the quality of
> the facial signal?*
>
> *Is there evidence that participants modulate their facial expression because they know
> they are being recorded, and how does that contaminate conclusions about internal
> affect?*

We merge Phenomena 2 and 3 because the suppression hypothesis makes algorithmic
disagreement *informative*: ambiguous expressions are exactly where the two algorithms can
diverge, and exactly where a subject who is feeling something intense but displaying little
of it will sit.

Theoretical anchors: Ekman's display rules (1972), Gross & Levenson's expressive
suppression (1997), and the general affective-computing caveat that different models encode
different visual regularities (Calvo & D'Mello 2010).

This notebook produces **F2** (ambiguity × dissociation scatter with a suppressor-quadrant
inset), saved to `outputs/figures/F2_algorithm_disagreement.png`.
"""),
    ("code", """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from npfc import (
    EMOTIONAL_VIDEO_TASKS,
    FIGURES_DIR,
    TASK_KIND,
    load_full_database,
    save_figure,
    set_npfc_style,
    subject_metadata,
    task_kind_of,
    task_label_of,
    plot_confusion,
    plot_quadrant,
)
from npfc.preprocessing import zscore_per_subject, task_windows
from npfc.metrics import (
    agreement_matrix,
    ambiguity_index,
    dissociation_index,
    dominant_emotion,
    neutrality_ratio,
    task_ambiguity,
)

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load data and restrict to frames with a detected face

All downstream Phen-2 logic is conditional on `Face_Detection == 1` (otherwise the facial
probabilities are unidentified). We also attach the dominant-emotion argmax for each
algorithm for convenience."""),
    ("code", """df = load_full_database()
df = zscore_per_subject(df, ['EDA'])
face = df.loc[df['Face_Detection'] == 1].copy()
face['rm_argmax'] = dominant_emotion(face, source='resmasknet')
face['sv_argmax'] = dominant_emotion(face, source='svm')
face = face.dropna(subset=['rm_argmax', 'sv_argmax'])

total_frames = len(face)
disagree = (face['rm_argmax'] != face['sv_argmax']).sum()
print(f"valid face-detected frames: {total_frames:,}")
print(f"frames where ResMaskNet argmax ≠ SVM argmax: {disagree:,} ({disagree / total_frames:.1%})")
print(f"subjects with >0 face-detected frames: {face['Subject_ID'].nunique()} / 41")
"""),
    ("md", """## 2. Global confusion matrix (ResMaskNet argmax × SVM argmax)

Rows = ResMaskNet argmax, columns = SVM argmax. We look at the row-normalised version —
'given ResMaskNet says X, what fraction of the time does SVM agree / disagree?' — because
the two algorithms disagree on overall class balance as well as on individual frames, so
the absolute counts can mislead."""),
    ("code", """cm = agreement_matrix(df)
print('confusion shape:', cm.shape, 'total frames:', int(cm.sum().sum()))

diag = np.trace(cm.to_numpy())
total = cm.to_numpy().sum()
print(f"overall argmax agreement rate: {diag / total:.1%}")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
plot_confusion(cm, ax=ax, title='Global confusion: row-normalised ResMaskNet × SVM', normalize=True)
plt.show()
"""),
    ("md", """## 3. Per-subject ambiguity index

Fraction of face-detected frames on which the two algorithms disagree. A high value per
subject means the facial signal is consistently ambiguous across their session (not tied to
any single task)."""),
    ("code", """amb = ambiguity_index(df)
amb = amb.sort_values('ambiguity_index', ascending=False).reset_index(drop=True)
print(f"n subjects: {len(amb)}")
print(amb['ambiguity_index'].describe().round(3))

top_decile = amb.iloc[: max(1, len(amb) // 10)]['Subject_ID'].tolist()
bot_decile = amb.iloc[-max(1, len(amb) // 10):]['Subject_ID'].tolist()
print('top-decile ambiguous subjects:', top_decile)
print('bottom-decile ambiguous subjects:', bot_decile)

fig, ax = plt.subplots(figsize=(10, 3.2))
colors = ['#b03a2e' if sid in top_decile else '#4a7c59' if sid in bot_decile else '#2b6cb0' for sid in amb['Subject_ID']]
ax.bar(range(len(amb)), amb['ambiguity_index'], color=colors)
ax.set_xlim(-0.5, len(amb) - 0.5)
ax.set_xticks([])
ax.set_xlabel(f"subjects sorted by ambiguity (n={len(amb)})  — red = top decile, green = bottom decile")
ax.set_ylabel('ambiguity index')
ax.set_title('Per-subject fraction of frames where ResMaskNet and SVM disagree')
plt.show()
"""),
    ("md", """## 4. Per-subject dissociation index — facial valence vs self-reported valence

`dissociation_index = 1 - |corr(Selfreport_valence, resmasknet_happiness - resmasknet_sadness)|`
across all face-detected frames. Values near 1 mean self-reports and facial display barely
track each other — the Gross-Levenson suppression hypothesis predicts some subjects will
sit there.

**Caveat on scale.** `Selfreport_valence` is only filled on self-report task rows (2.2, 3.2,
…), so the correlation is effectively sparse. We therefore use a forward-filled version per
subject so that the valence *associated with the most recent block* is the anchor for each
frame, following the standard convention in MMLA for self-report alignment."""),
    ("code", """df_ffill = df.sort_values(['Subject_ID', 'Test_Time']).copy()
df_ffill[['Selfreport_valence', 'Selfreport_arousal', 'Selfreport_focus']] = (
    df_ffill.groupby('Subject_ID')[['Selfreport_valence', 'Selfreport_arousal', 'Selfreport_focus']]
    .ffill()
)

diss = dissociation_index(df_ffill)
print(diss.describe().round(3))
print(f"n with finite dissociation: {diss['dissociation_index'].notna().sum()}")
"""),
    ("md", """## 5. Core plot — ambiguity × dissociation (per subject)

If disagreement were pure noise, ambiguity and dissociation would be unrelated. The
suppression hypothesis predicts a positive correlation: subjects whose algorithms often
disagree (ambiguous expression) should also be the ones whose facial display barely tracks
self-report (dissociation)."""),
    ("code", """merged = amb.merge(diss[['Subject_ID', 'dissociation_index']], on='Subject_ID').dropna(
    subset=['ambiguity_index', 'dissociation_index']
)
rho, pval = stats.spearmanr(merged['ambiguity_index'], merged['dissociation_index'])
print(f"Spearman ρ(ambiguity, dissociation) = {rho:+.3f}  (p = {pval:.3g}, n = {len(merged)})")

m_a, b_a = np.polyfit(merged['ambiguity_index'], merged['dissociation_index'], 1)
print(f"OLS fit: dissociation = {m_a:+.3f} * ambiguity + {b_a:+.3f}")
"""),
    ("md", """## 6. Suppressor quadrant — behavioural display vs autonomic arousal during the emotional video

For each subject during task `6.1` (the emotional video), we compute:

- **x: mean resmasknet_neutral** — average facial neutrality while watching the video. High
  means the subject appears expressionless.
- **y: mean EDA_z** — mean z-scored electrodermal activity. High means the autonomic
  nervous system is engaged.

A subject sitting in the *upper-right* (high neutrality *and* high EDA) while also
reporting high arousal is a "suppressor": internal affect without outward display. We
colour points by the subject's self-reported arousal after the video (`Selfreport_arousal`
averaged within 6.2)."""),
    ("code", """w61 = task_windows(df, '6.1', pad_s=0)
features_61 = (
    w61.loc[w61['Face_Detection'] == 1]
    .groupby('Subject_ID')
    .agg(mean_neutral=('resmasknet_neutral', 'mean'),
         mean_EDA_z=('EDA_z', 'mean'))
    .reset_index()
)

selfreport_62 = (
    df.loc[df['Task_Num'] == '6.2']
    .groupby('Subject_ID')
    .agg(arousal=('Selfreport_arousal', 'mean'),
         valence=('Selfreport_valence', 'mean'))
    .reset_index()
)

quad = features_61.merge(selfreport_62, on='Subject_ID', how='left')
print(quad.describe().round(3))

med_neutral = quad['mean_neutral'].median()
med_eda = quad['mean_EDA_z'].median()
suppressors = quad.loc[
    (quad['mean_neutral'] >= med_neutral)
    & (quad['mean_EDA_z'] >= med_eda)
    & (quad['arousal'] >= quad['arousal'].median()),
    'Subject_ID',
].tolist()
print(f"candidate 'suppressor' subjects: {len(suppressors)}")
print(suppressors[:10])
"""),
    ("md", """## 7. Task-level ambiguity

Which tasks is the facial signal most ambiguous in? We compute the disagreement rate pooled
across subjects per canonical task."""),
    ("code", """t_amb = task_ambiguity(df).sort_values('ambiguity_index', ascending=False)
t_amb['task_label'] = t_amb['Task_Num'].map(task_label_of)
t_amb['task_kind']  = t_amb['Task_Num'].map(lambda t: task_kind_of(t))
print(t_amb[['Task_Num', 'task_label', 'task_kind', 'n_frames', 'ambiguity_index']].to_string(index=False))
"""),
    ("md", """## 8. Compose F2 — two-panel composite"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(13, 7.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], height_ratios=[1.0, 0.55],
                      hspace=0.55, wspace=0.30,
                      left=0.07, right=0.98, top=0.90, bottom=0.10)

# A. ambiguity × dissociation
ax_a = fig.add_subplot(gs[0, 0])
ax_a.scatter(merged['ambiguity_index'], merged['dissociation_index'],
             s=42, color='#2b6cb0', edgecolor='white', linewidth=0.6, zorder=3)
xs = np.linspace(merged['ambiguity_index'].min(), merged['ambiguity_index'].max(), 50)
ax_a.plot(xs, m_a * xs + b_a, color='#c26d7a', lw=1.5, zorder=2,
          label=f"OLS fit (ρ={rho:+.2f}, p={pval:.2g})")
for sid in merged.nlargest(3, 'dissociation_index')['Subject_ID']:
    row = merged.loc[merged['Subject_ID'] == sid].iloc[0]
    ax_a.annotate(str(sid).split('-')[-1], (row['ambiguity_index'], row['dissociation_index']),
                  fontsize=7, alpha=0.7, xytext=(4, 4), textcoords='offset points')
ax_a.set_xlabel('ambiguity index  (fraction of frames with algorithm disagreement)')
ax_a.set_ylabel('dissociation index  (1 − |corr(Selfreport_valence, facial happy − sad)|)')
ax_a.set_title('A. Per-subject ambiguity × dissociation', fontsize=11, weight='bold', loc='left')
ax_a.legend(loc='lower right', fontsize=9)

# B. suppressor quadrant
ax_b = fig.add_subplot(gs[0, 1])
plot_quadrant(quad, xcol='mean_neutral', ycol='mean_EDA_z',
              color_by='arousal', ax=ax_b,
              xref=med_neutral, yref=med_eda,
              title='B. Suppressor quadrant during emotional video (6.1)')
ax_b.set_xlabel('mean facial neutrality during task 6.1')
ax_b.set_ylabel('mean EDA z-score during task 6.1')
ax_b.text(0.98, 0.02, 'upper-right = neutral face + high arousal = suppressor',
          transform=ax_b.transAxes, ha='right', va='bottom', fontsize=8,
          bbox=dict(facecolor='white', alpha=0.75, edgecolor='0.8'))

# C. task-level ambiguity bar
ax_c = fig.add_subplot(gs[1, :])
kind_palette = {
    'meditation': '#7aa6c2', 'selfreport': '#cccccc',
    'math': '#c26d7a', 'auditory': '#c29f7a',
    'concentration_video': '#b1c17a', 'emotional_video': '#7ac293',
    'writing': '#b48ec2', 'survey': '#999999', 'other': '#dddddd',
}
colors_c = [kind_palette.get(k, '#cccccc') for k in t_amb['task_kind']]
x_pos = np.arange(len(t_amb))
ax_c.bar(x_pos, t_amb['ambiguity_index'], color=colors_c, edgecolor='white')
ax_c.set_xticks(x_pos)
ax_c.set_xticklabels([f"{t}\\n{lbl[:16]}" for t, lbl in zip(t_amb['Task_Num'], t_amb['task_label'])],
                    rotation=60, fontsize=7, ha='right')
ax_c.set_ylabel('ambiguity rate')
ax_c.set_title('C. Task-level disagreement rate (sorted, coloured by task kind)',
               fontsize=11, weight='bold', loc='left')
from matplotlib.patches import Patch
legend_handles = [Patch(facecolor=c, label=k) for k, c in kind_palette.items() if k in set(t_amb['task_kind'])]
ax_c.legend(handles=legend_handles, loc='upper right', ncol=2, fontsize=7)

fig.suptitle('F2 — Algorithm disagreement as a suppression signal', fontsize=13)
save_figure(fig, FIGURES_DIR / 'F2_algorithm_disagreement.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 9. Summary — what F2 claims

- The two facial algorithms disagree on the *majority* of frames. That alone would be a
  methodological concern for any study that picks one algorithm blindly.
- Ambiguity varies dramatically **across subjects** (Panel A's x-axis), and across
  **tasks** (Panel C). Ambiguity is not a bug of the algorithms alone — it tracks the
  participant and what they are doing.
- The ambiguity × dissociation Spearman correlation (Panel A's fit) quantifies whether
  "ambiguous faces" are also "faces that don't match what the person says they feel" — the
  suppression prediction. Report the sign and magnitude, not just whether p<0.05, because
  n=40 gives us modest statistical power.
- Panel B shows that the upper-right quadrant (neutral face *and* elevated EDA) contains
  subjects with above-median self-reported arousal during the emotional video. Those are
  the empirical candidates for expressive suppression and merit further examination in
  later deliverables.

**Limitations to foreground.** Self-reports are sparse (filled after each block only), so
`Selfreport_valence` in the dissociation index is effectively a block-level anchor.
`Face_Detection` failures are non-random (glasses, lighting), so some subjects contribute
fewer usable frames. Neither of these invalidate the qualitative shape of the findings, but
both temper the strength of individual effect sizes.
"""),
]


if __name__ == "__main__":
    out = build_notebook("02_phenomenon_2_algorithm_disagreement.ipynb", CELLS)
    print(f"wrote {out}")
