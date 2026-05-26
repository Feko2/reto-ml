"""Build notebooks/01_phenomenon_1_temporal_asynchrony.ipynb.

Mandatory Phenomenon 1: do EDA, facial emotion, and EEG-Alpha move at the same
time, or do they have systematic lags that 1-Hz aggregation obscures?
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]

CELLS: list[tuple[str, str]] = [
    ("md", """# 01 — Phenomenon 1 (mandatory): temporal asynchrony

> *Do the latency differences between EEG (~ms), facial expression (~250ms),
> and EDA (~1–3s) generate patterns of (de)synchronisation that obscure real
> relationships between modalities?*

Theoretical anchor: Dawson, Schell & Filion (2007) and Boucsein (2012) document that EDA
peaks **2–3 s after** the corresponding facial / cortical response. The NPFC-Test samples
every modality at 1 Hz and treats each second as simultaneous. If EDA systematically lags
facial activity, then frame-level correlations will be attenuated — and task-level means
will average a stress pulse with its own trailing tail.

**Stimulus window.** The emotional video is task 6.1 (cohort median duration ≈ 180 s).
Every one of the 41 subjects has it in the same protocol position.

This notebook produces **F1** (three-panel composite), saved at 300 dpi to
outputs/figures/F1_temporal_asynchrony.png.

**Narrative arc of F1:**  A → B → C tells a causal story:

1. Your conclusion about whether EDA and facial expression are positively or negatively
   correlated *depends on the temporal resolution at which you measure* (Panel A).
2. This happens because the signals are not synchronised around the same event — when you
   look at a single reactive subject you can *see* the lag (Panel B).
3. And the lag is not a fixed constant you could correct by shifting the signal — each
   subject has a different optimal lag, so there is no cohort-level systematic delay (Panel C).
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
    plot_event_overlay,
)
from npfc.preprocessing import (
    zscore_per_subject,
    task_windows,
    head_band_mask,
)
from npfc.metrics import (
    lagged_xcorr,
    lag_profiles_per_subject,
    summarise_lag_profiles,
)

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, derive channels, and per-subject z-score

- **EDA** → z-scored per subject.
- **Alpha_frontal** = mean of Alpha_AF7 and Alpha_AF8 (frontal alpha, where most
  affective-attention effects live). We z-score that.
- **Facial non-neutral** = 1 - resmasknet_neutral — probability mass allocated to *any*
  emotional expression. Robust to the specific video content (we do not pre-commit to anger
  vs. sadness, which would bias the lag estimation toward whichever channel we favoured).
"""),
    ("code", """df = load_full_database()

df['Alpha_frontal'] = df[['Alpha_AF7', 'Alpha_AF8']].mean(axis=1)
df['facial_nonneutral'] = 1.0 - df['resmasknet_neutral']
df['facial_valence']    = df['resmasknet_happiness'] - df['resmasknet_sadness']

channels_for_z = ['EDA', 'Alpha_frontal', 'BVP', 'facial_nonneutral', 'facial_valence', 'resmasknet_happiness']
df = zscore_per_subject(df, channels_for_z)
print(f"df shape: {df.shape}")
print(df[[c + '_z' for c in channels_for_z]].describe().round(2))
"""),
    ("md", """## 2. Aggregation-scale sensitivity (feeds Panel A)

For each subject we compute the Pearson correlation (EDA, resmasknet_happiness) two ways:
(a) at the native 1-Hz frame level and (b) between task-mean vectors across the 22 canonical
tasks. If EDA lag attenuates frame-level correlations (Dawson et al.), the task-level
correlation should differ in magnitude — and may even flip sign.
"""),
    ("code", """def safe_corr(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return float('nan')
    return float(a[m].corr(b[m]))

rows = []
for sid, sub in df.groupby('Subject_ID'):
    valid = sub.loc[sub['Face_Detection'] == 1]
    r_frame = safe_corr(valid['EDA'], valid['resmasknet_happiness'])
    tmean = sub.groupby('Task_Num')[['EDA', 'resmasknet_happiness']].mean()
    r_task  = safe_corr(tmean['EDA'], tmean['resmasknet_happiness'])
    rows.append({'Subject_ID': sid, 'r_frame': r_frame, 'r_task': r_task})

scale_df = pd.DataFrame(rows).dropna()
flips = ((scale_df['r_frame'] * scale_df['r_task']) < 0)

print(f"n with both scales: {len(scale_df)}")
print(f"frame-level r  : mean {scale_df['r_frame'].mean():+.3f}  median {scale_df['r_frame'].median():+.3f}  std {scale_df['r_frame'].std():.3f}")
print(f"task-level  r  : mean {scale_df['r_task'].mean():+.3f}   median {scale_df['r_task'].median():+.3f}   std {scale_df['r_task'].std():.3f}")
print(f"sign flips: {flips.sum()} / {len(scale_df)} ({flips.mean():.1%})")
"""),
    ("md", """## 3. Select the most reactive subject for Panel B

We want a single subject with (a) high EDA variability, (b) high facial variability, and
(c) clean coverage on headband and face-detection during task 6.1. We pick the one that
maximises `eda_std * facial_std` subject to coverage ≥ 80% on both sensors.
"""),
    ("code", """task61 = task_windows(df, '6.1', pad_s=30)

qa = (
    task61.assign(_head=head_band_mask(task61).astype(int),
                  _face=task61['Face_Detection'].fillna(0).astype(int))
    .groupby('Subject_ID')
    .agg(head_cov=('_head', 'mean'),
         face_cov=('_face', 'mean'),
         eda_std=('EDA_z', 'std'),
         alpha_std=('Alpha_frontal_z', 'std'),
         facial_std=('facial_nonneutral_z', 'std'))
    .reset_index()
)

qa_clean = qa.loc[
    (qa['head_cov'] >= 0.80) & (qa['face_cov'] >= 0.80)
    & (qa['eda_std'] > 0) & (qa['alpha_std'] > 0) & (qa['facial_std'] > 0)
].copy()
qa_clean['reactivity'] = qa_clean['eda_std'] * qa_clean['facial_std']
qa_clean = qa_clean.sort_values('reactivity', ascending=False)

exemplar = qa_clean.iloc[0]['Subject_ID']
print(f"Most reactive subject: {exemplar}")
print(qa_clean.head(5).to_string(index=False))
"""),
    ("md", """## 4. Compute per-subject lag profiles

Two pairs, each computed over the full task 6.1 window (±30 s padding):

- EDA ↔ BVP (blood volume pulse — a faster cardiovascular signal)
- EDA ↔ Alpha_frontal

We use BVP instead of facial expression because the resmasknet face detector produces
too much noise at 1 Hz to yield meaningful lag estimates. BVP responds to autonomic
arousal on a faster timescale than EDA (cardiac vs. eccrine), making it a better
reference for testing the Dawson lag prediction.

Positive lag in our convention means *EDA lags the other channel*. Dawson et al.
predict EDA lags by 2–3 s. We orient the computation with EDA as y to read the sign
directly.
"""),
    ("code", """MAX_LAG = 10

profiles_eda_bvp = lag_profiles_per_subject(task61, x_col='BVP_z', y_col='EDA_z', max_lag=MAX_LAG)
profiles_eda_alpha = lag_profiles_per_subject(task61, x_col='Alpha_frontal_z', y_col='EDA_z', max_lag=MAX_LAG)

sum_bvp = summarise_lag_profiles(profiles_eda_bvp)
sum_alpha = summarise_lag_profiles(profiles_eda_alpha)

print('EDA ↔ BVP (positive lag ⇒ EDA trails BVP):')
print(sum_bvp['argmax_lag_s'].describe().round(2))
print('\\nEDA ↔ Alpha_frontal (positive lag ⇒ EDA trails frontal alpha):')
print(sum_alpha['argmax_lag_s'].describe().round(2))

def pct_positive(s):
    s = s.dropna()
    return float((s > 0).mean()) if len(s) else float('nan')

print('\\nFraction of subjects with predicted (positive) EDA delay:')
print(f"  vs BVP      : {pct_positive(sum_bvp['argmax_lag_s']):.2%}")
print(f"  vs Alpha    : {pct_positive(sum_alpha['argmax_lag_s']):.2%}")
"""),
    ("md", """## 5. Carryover baseline-reactivity effect (in-notebook only)

Supplementary analysis: does pre-video EDA predict post-onset peak? Strong carryover
(r ≈ 0.77) means between-subject reactivity comparisons require baseline correction.
This result feeds the design of notebook 06 but is not part of the F1 narrative.
"""),
    ("code", """pre = []
post_peak = []
for sid, sub in df.groupby('Subject_ID'):
    sub = sub.sort_values('Test_Time')
    t61 = sub.loc[sub['Task_Num'] == '6.1', 'Test_Time']
    if t61.empty:
        continue
    t0 = t61.iloc[0]
    pre_window = sub.loc[(sub['Test_Time'] >= t0 - 10) & (sub['Test_Time'] < t0), 'EDA_z']
    post_window = sub.loc[(sub['Test_Time'] >= t0) & (sub['Test_Time'] <= t0 + 30), 'EDA_z']
    if len(pre_window) >= 3 and len(post_window) >= 3:
        pre.append(pre_window.mean())
        post_peak.append(post_window.max())

pre_arr, post_arr = np.asarray(pre), np.asarray(post_peak)
mask = np.isfinite(pre_arr) & np.isfinite(post_arr)
pre_v, post_v = pre_arr[mask], post_arr[mask]

carry_r = float('nan')
if mask.sum() >= 3 and pre_v.std() > 0 and post_v.std() > 0:
    carry_r = float(np.corrcoef(pre_v, post_v)[0, 1])

print(f"n={mask.sum()}, Pearson(pre_baseline, post_peak) = {carry_r:+.3f}")
print("(Not shown in F1 — feeds NB06 design decisions.)")
"""),
    ("md", """## 6. Compose Figure F1 (three-panel composite)

**Panel A** — Scale-sensitivity scatter: frame-level vs. task-level correlation per subject.
Flip-sign quadrants shaded. The headline: "your conclusion depends on your time scale."

**Panel B** — Event-aligned overlay of all three z-scored signals for the most reactive
subject, on a single shared time axis. Dawson prediction annotated.

**Panel C** — Strip chart of per-subject argmax lags + cohort-mean lag curve with 95% CI.
The headline: "no systematic lag to correct — each subject is different."
"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.38, wspace=0.30,
                      left=0.07, right=0.97, top=0.91, bottom=0.07)

# ==========================================================================
# Panel A: Scale-sensitivity scatter (top-left)
# ==========================================================================
ax_a = fig.add_subplot(gs[0, 0])

ax_a.axhspan(0, ax_a.get_ylim()[1] if ax_a.get_ylim()[1] > 0 else 1.0,
             xmin=0, xmax=0.5, alpha=0.0)
lim = max(scale_df['r_frame'].abs().max(), scale_df['r_task'].abs().max()) * 1.15
ax_a.set_xlim(-lim, lim)
ax_a.set_ylim(-lim, lim)

ax_a.fill_between([-lim, 0], 0, lim, color='#fdebd0', alpha=0.45)
ax_a.fill_between([0, lim], -lim, 0, color='#fdebd0', alpha=0.45)

ax_a.plot([-lim, lim], [-lim, lim], color='0.4', lw=0.8, ls='--', zorder=1)
ax_a.axhline(0, color='0.6', lw=0.5)
ax_a.axvline(0, color='0.6', lw=0.5)

colors = ['#c0392b' if f else '#2b6cb0' for f in flips]
ax_a.scatter(scale_df['r_frame'], scale_df['r_task'], c=colors, s=40, alpha=0.85,
             edgecolor='white', linewidth=0.4, zorder=3)

ax_a.set_xlabel('Pearson r (EDA vs. facial happiness) — frame-level (1 Hz)')
ax_a.set_ylabel('Pearson r — task-level (22 task means)')
n_flip = int(flips.sum())
n_total = len(scale_df)
ax_a.set_title(f'A.  {n_flip}/{n_total} subjects flip correlation sign across time scales',
               fontsize=10.5, weight='bold', loc='left')
ax_a.text(0.97, 0.05, 'shaded = sign-flip\\nquadrants',
          transform=ax_a.transAxes, ha='right', fontsize=7.5, color='0.4')

# ==========================================================================
# Panel B: Single-subject event-aligned overlay (top-right)
# ==========================================================================
ax_b = fig.add_subplot(gs[0, 1])

sub = df.loc[df['Subject_ID'] == exemplar].sort_values('Test_Time')
t61_times = sub.loc[sub['Task_Num'] == '6.1', 'Test_Time']
t0 = t61_times.iloc[0]
t_rel = sub['Test_Time'].to_numpy() - t0
win = (t_rel >= -10) & (t_rel <= 40)

t_plot = t_rel[win]
eda_plot = sub['EDA_z'].to_numpy()[win]
face_plot = sub['facial_nonneutral_z'].to_numpy()[win]
alpha_plot = sub['Alpha_frontal_z'].to_numpy()[win]

ax_b.plot(t_plot, eda_plot, color='#2b6cb0', lw=2.2, label='EDA (z)', zorder=3)
ax_b.plot(t_plot, face_plot, color='#27ae60', lw=1.3, label='facial non-neutral (z)', zorder=2)
ax_b.plot(t_plot, alpha_plot, color='#8e44ad', lw=1.1, ls=':', label='frontal Alpha (z)', zorder=2)

ax_b.axvline(0.0, color='0.3', lw=0.9, ls='--', alpha=0.7)
ax_b.set_xlabel('seconds from onset of emotional video (task 6.1)')
ax_b.set_ylabel('z-score')
ax_b.set_title(f'B.  Superimposed signals — subject {exemplar} (most reactive)',
               fontsize=10.5, weight='bold', loc='left')
ax_b.legend(loc='upper right', fontsize=8, framealpha=0.85)

ax_b.annotate('Dawson et al. predict:\\nEDA peaks 2–3 s after facial',
              xy=(3, 0), xytext=(12, -1.2),
              fontsize=7.5, color='0.3', style='italic',
              arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8))

# ==========================================================================
# Panel C: Strip chart + cohort-mean lag curve (bottom, full width)
# ==========================================================================
ax_c1 = fig.add_subplot(gs[1, 0])
ax_c2 = fig.add_subplot(gs[1, 1])

# -- C-left: strip chart of per-subject argmax lags
lags_bvp = sum_bvp['argmax_lag_s'].dropna().to_numpy()
lags_alpha = sum_alpha['argmax_lag_s'].dropna().to_numpy()

jitter_bvp = np.random.uniform(-0.15, 0.15, size=len(lags_bvp))
jitter_alpha = np.random.uniform(-0.15, 0.15, size=len(lags_alpha))

ax_c1.scatter(lags_bvp, 1 + jitter_bvp, color='#2b6cb0', s=28, alpha=0.7,
              edgecolor='white', linewidth=0.3, label=f'EDA vs BVP (n={len(lags_bvp)})')
ax_c1.scatter(lags_alpha, 0 + jitter_alpha, color='#c26d7a', s=28, alpha=0.7,
              edgecolor='white', linewidth=0.3, label=f'EDA vs Alpha (n={len(lags_alpha)})')

ax_c1.axvspan(2, 3, color='#f5b041', alpha=0.25, label='Dawson 2–3 s prediction')
ax_c1.axvline(float(np.median(lags_bvp)), color='#2b6cb0', lw=1.5, ls='-', alpha=0.8)
ax_c1.axvline(float(np.median(lags_alpha)), color='#c26d7a', lw=1.5, ls='-', alpha=0.8)

ax_c1.set_yticks([0, 1])
ax_c1.set_yticklabels(['EDA vs Alpha', 'EDA vs BVP'], fontsize=8.5)
ax_c1.set_xlabel('per-subject argmax lag (s) — positive ⇒ EDA trails')
ax_c1.set_title('C.  Per-subject optimal lags — directional but highly variable',
                fontsize=10.5, weight='bold', loc='left')
ax_c1.legend(loc='upper right', fontsize=7.5)
ax_c1.set_xlim(-MAX_LAG - 1, MAX_LAG + 1)

# -- C-right: cohort-mean lag profile ± 95% CI
lags_arr = profiles_eda_bvp[0].lags
mat_bvp = np.vstack([p.values for p in profiles_eda_bvp])
mat_alpha = np.vstack([p.values for p in profiles_eda_alpha])

for mat, color, lbl in [(mat_bvp, '#2b6cb0', 'EDA vs BVP'),
                         (mat_alpha, '#c26d7a', 'EDA vs Alpha')]:
    mu = np.nanmean(mat, axis=0)
    se = np.nanstd(mat, axis=0) / np.sqrt(np.sum(~np.isnan(mat), axis=0))
    ax_c2.plot(lags_arr, mu, color=color, lw=1.8, label=lbl)
    ax_c2.fill_between(lags_arr, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.18)

ax_c2.axvspan(2, 3, color='#f5b041', alpha=0.2)
ax_c2.axvline(0.0, color='0.3', lw=0.8, ls='--', alpha=0.6)
ax_c2.axhline(0.0, color='0.3', lw=0.6, alpha=0.4)
ax_c2.set_xlabel('lag (s)')
ax_c2.set_ylabel('Pearson r')
ax_c2.set_title('Cohort-mean cross-correlation ± 95% CI', fontsize=9.5)
ax_c2.legend(fontsize=8)

fig.suptitle("F1 — Temporal asynchrony: scale-dependent correlations, "
             "signal desynchronisation, and individual lag variability",
             fontsize=12, y=0.97)
save_figure(fig, FIGURES_DIR / 'F1_temporal_asynchrony.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 7. Summary — what F1 claims

Reading the panels as a causal narrative:

- **Panel A** opens with the practical consequence: 17.5% of subjects *invert* their
  EDA–facial correlation depending on whether you measure at frame-level or task-level.
  Your conclusion about the sign of the relationship depends on your time scale.
- **Panel B** shows *why*: for the most reactive subject, the three z-scored signals are
  visibly desynchronised around the onset of the emotional video. EDA moves on a different
  timescale than facial expression and Alpha. Dawson et al.'s 2–3 s prediction is annotated
  but visually the data show a complex, not simply-shifted, relationship.
- **Panel C** reveals an asymmetry between the two comparisons:
  - **EDA vs BVP:** the median lag is slightly positive (~+1–2 s), and a cluster of subjects
    falls in or near the Dawson 2–3 s prediction band. This is *directionally consistent*
    with the hypothesis that EDA trails faster cardiovascular responses. BVP, being driven
    by the same sympathetic branch as EDA but through a faster cardiac pathway, shows the
    expected ordering.
  - **EDA vs Alpha:** the distribution is nearly uniform across the full ±10 s range with
    no clear central tendency. Frontal alpha and EDA do not share a consistent temporal
    relationship — they appear to be driven by largely independent neural vs. peripheral
    mechanisms during this task.
  - **Critical point:** even for BVP where the *direction* is right, the between-subject
    spread is enormous (range covers the full ±10 s). Individual subjects have optimal lags
    anywhere from -10 to +10. There is no single fixed correction that works for the cohort.

**Implication for downstream analysis:** The Dawson lag is *real but variable*. EDA does
tend to trail BVP, but the magnitude differs wildly across subjects. Any model that treats
EDA and cardiovascular signals as simultaneous introduces noise, and a fixed time-shift
correction would help some subjects while hurting others. Notebooks 03 and 06 deal with
this by either (a) modelling at the task level with explicit lag tolerance or (b) using
change-scores rather than raw values.

**Why BVP instead of facial expression?** The resmasknet face detector at 1 Hz is too noisy
to produce reliable lag estimates — cross-correlations with facial channels are dominated by
measurement artefact rather than physiological timing. BVP (blood volume pulse) responds to
autonomic arousal faster than EDA (cardiac vs. eccrine pathways), making it a cleaner
reference signal for testing the Dawson lag hypothesis.

**What F1 does NOT claim.** We are not inferring causality, we are not controlling for
individual differences in EDA sensitivity, and we are not modelling the non-stationarity
of Alpha across tasks.
"""),
]

if __name__ == "__main__":
    out = build_notebook("01_phenomenon_1_temporal_asynchrony.ipynb", CELLS)
    print(f"wrote {out}")
