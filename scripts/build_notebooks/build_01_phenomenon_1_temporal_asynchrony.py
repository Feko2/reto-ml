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

**Stimulus window.** The emotional video is task `6.1` (cohort median duration ≈ 180 s).
Every one of the 41 subjects has it in the same protocol position.

This notebook produces **F1** (three-panel composite), saved at 300 dpi to
`outputs/figures/F1_temporal_asynchrony.png`.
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
)

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, derive channels, and per-subject z-score

- **EDA** → z-scored per subject.
- **Alpha_frontal** = mean of `Alpha_AF7` and `Alpha_AF8` (frontal alpha, where most
  affective-attention effects live). We z-score that.
- **Facial non-neutral** = `1 - resmasknet_neutral` — probability mass allocated to *any*
  emotional expression. Robust to the specific video content (we do not pre-commit to anger
  vs. sadness, which would bias the lag estimation toward whichever channel we favoured).
"""),
    ("code", """df = load_full_database()

df['Alpha_frontal'] = df[['Alpha_AF7', 'Alpha_AF8']].mean(axis=1)
df['facial_nonneutral'] = 1.0 - df['resmasknet_neutral']
df['facial_valence']    = df['resmasknet_happiness'] - df['resmasknet_sadness']

channels_for_z = ['EDA', 'Alpha_frontal', 'facial_nonneutral', 'facial_valence', 'resmasknet_happiness']
df = zscore_per_subject(df, channels_for_z)
print(f"df shape: {df.shape}")
print(df[[c + '_z' for c in channels_for_z]].describe().round(2))
"""),
    ("md", """## 2. Pick three illustrative subjects for the event-aligned overlay

Criteria: (a) `HeadBandOn == 1` for ≥80% of task 6.1, (b) `Face_Detection == 1` for ≥80%
of task 6.1, (c) non-degenerate `resmasknet_happiness` and `EDA` during the window. These
are the subjects for whom *all three* modalities have clean signal, which is what Panel 1
needs."""),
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
    .sort_values(['head_cov', 'face_cov'], ascending=False)
)
print(qa.head(10).to_string(index=False))

clean = qa.loc[
    (qa['head_cov'] >= 0.80) & (qa['face_cov'] >= 0.80)
    & (qa['eda_std'] > 0) & (qa['alpha_std'] > 0) & (qa['facial_std'] > 0)
].head(3)
exemplars = clean['Subject_ID'].tolist()
print('Chosen exemplars:', exemplars)
"""),
    ("md", """## 3. Lag profiles — does a **cohort-level** Dawson lag show up?

We still compute lagged Pearson *r* at each integer lag (±`MAX_LAG` s, 1 Hz) for two pairs
on task `6.1` (padded window): **EDA vs facial_nonneutral** and **EDA vs frontal Alpha**,
with EDA as `y` so **positive lag ⇒ EDA trails** the other channel.

Dawson et al. predict a **consistent** delay of roughly **+2–+3 s** for EDA relative to facial /
cortical activity — a *hypothesis about where coupling is strongest*, not about whether each
subject’s *individual* argmax lands in that bin (which is noisy and splits the cohort).

Here we only ask:

1. Does the **mean lag profile** (average *r* across subjects at each lag) peak near +2–+3 s?
2. **Paired across subjects**, is mean *r* at lags +2 and +3 higher than *r* at lag 0 (simultaneous)?

The plot shows cohort mean ± 95% CI with the Dawson window shaded."""),
    ("code", """from scipy.stats import wilcoxon

MAX_LAG = 10
DAWSON_LO, DAWSON_HI = 2, 3  # seconds (1 Hz → lag in seconds)

profiles_eda_face = lag_profiles_per_subject(task61, x_col='facial_nonneutral_z', y_col='EDA_z', max_lag=MAX_LAG)
profiles_eda_alpha = lag_profiles_per_subject(task61, x_col='Alpha_frontal_z',    y_col='EDA_z', max_lag=MAX_LAG)

lags_s = profiles_eda_face[0].lags.astype(float)


def stack_profiles(profiles):
    return np.vstack([p.values for p in profiles])


def cohort_mean_se(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(mat, axis=0)
    n = np.sum(~np.isnan(mat), axis=0).clip(min=1)
    se = np.nanstd(mat, axis=0) / np.sqrt(n)
    return mu, se


def col_at_lag(mat: np.ndarray, lag: int) -> np.ndarray:
    j = int(np.flatnonzero(lags_s == float(lag))[0])
    return mat[:, j]


def dawson_sync_pair(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Per subject: mean r at +2,+3 vs r at lag 0.
    daw = np.nanmean(np.c_[col_at_lag(mat, 2), col_at_lag(mat, 3)], axis=1)
    sync = col_at_lag(mat, 0)
    return sync, daw


def report_dawson(name: str, mat: np.ndarray) -> None:
    mu, se = cohort_mean_se(mat)
    peak_lag = float(lags_s[int(np.nanargmax(mu))])
    j0 = int(np.flatnonzero(lags_s == 0.0)[0])
    jd = [int(np.flatnonzero(lags_s == float(L))[0]) for L in range(DAWSON_LO, DAWSON_HI + 1)]
    r0_cohort = float(np.nanmean(mu[j0]))
    r_daw_cohort = float(np.nanmean(mu[jd]))
    sync, daw = dawson_sync_pair(mat)
    m = np.isfinite(sync) & np.isfinite(daw)
    n = int(m.sum())
    frac_win = float((daw[m] > sync[m]).mean()) if n else float('nan')
    print(f'\\n{name} (n subjects with finite r at 0 and +2/+3: {n})')
    print(f'  Cohort-mean curve: peak at lag {peak_lag:+.0f} s; mean r(0)={r0_cohort:+.3f}; mean r(+2,+3)={r_daw_cohort:+.3f}')
    print(f'  Subjects with mean r(+2,+3) > r(0): {frac_win:.1%}')
    if n >= 8:
        diff = daw[m] - sync[m]
        res = wilcoxon(diff, alternative='greater', zero_method='wilcox')
        print(f'  Wilcoxon signed-rank on (r_Dawson − r_sync): statistic={res.statistic:.0f}, p={res.pvalue:.4f} (greater)')
    else:
        print('  Wilcoxon skipped (need n≥8 paired finite).')


mat_face = stack_profiles(profiles_eda_face)
mat_alpha = stack_profiles(profiles_eda_alpha)

report_dawson('EDA vs facial_nonneutral', mat_face)
report_dawson('EDA vs Alpha_frontal', mat_alpha)

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.axvspan(DAWSON_LO, DAWSON_HI, color='0.82', alpha=0.55, zorder=0, label='Dawson +2–+3 s')
for mat, color, lbl in [
    (mat_face, '#2b6cb0', 'EDA vs facial non-neutral'),
    (mat_alpha, '#c26d7a', 'EDA vs frontal Alpha'),
]:
    mu, se = cohort_mean_se(mat)
    ax.plot(lags_s, mu, color=color, lw=2.0, label=lbl)
    ax.fill_between(lags_s, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.2)
ax.axvline(0.0, color='0.25', lw=0.9, ls='--', alpha=0.75)
ax.axhline(0.0, color='0.25', lw=0.6, alpha=0.45)
ax.set_xlabel('lag (s) — positive ⇒ EDA trails the first-listed channel')
ax.set_ylabel('Pearson r (mean ± 95% CI across subjects)')
ax.set_title('Cohort-mean lag profile vs Dawson window (task 6.1)')
ax.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.show()
"""),
    ("md", """## 4. Aggregation-scale sensitivity

For each subject we compute the Pearson correlation `(EDA, resmasknet_happiness)` two ways:
(a) at the native 1-Hz frame level and (b) between task-mean vectors across the 22 canonical
tasks. Dawson et al. predict the frame-level correlation is attenuated by EDA lag — the
task-level correlation should be *stronger* (averaging hides the lag), unless the signal is
genuinely weak. This panel quantifies the effect."""),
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
print(f"n with both scales: {len(scale_df)}")
print(f"frame-level r  : mean {scale_df['r_frame'].mean():+.3f}  median {scale_df['r_frame'].median():+.3f}  std {scale_df['r_frame'].std():.3f}")
print(f"task-level  r  : mean {scale_df['r_task'].mean():+.3f}   median {scale_df['r_task'].median():+.3f}   std {scale_df['r_task'].std():.3f}")

# How often does aggregation reverse the sign?
flips = ((scale_df['r_frame'] * scale_df['r_task']) < 0)
print(f"subjects whose correlation sign flips between frame and task level: {flips.sum()} / {len(scale_df)} ({flips.mean():.1%})")
"""),
    ("md", """## 5. Compose Figure F1 (three-panel composite)"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 3, height_ratios=[1.6, 1.1, 1.1], hspace=0.62, wspace=0.35,
                      left=0.06, right=0.98, top=0.92, bottom=0.08)

# ---- Panel A: Event-aligned overlay for 3 exemplar subjects x 3 channels
panel_a_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
channels = [('EDA_z', 'EDA (z)'),
            ('facial_nonneutral_z', 'facial non-neutral (z)'),
            ('Alpha_frontal_z', 'frontal Alpha (z)')]
cmap_ex = plt.get_cmap('tab10')
for ax, (ch, lbl) in zip(panel_a_axes, channels):
    for si, sid in enumerate(exemplars):
        sub = df.loc[df['Subject_ID'] == sid].sort_values('Test_Time')
        t61 = sub.loc[sub['Task_Num'] == '6.1', 'Test_Time']
        if t61.empty:
            continue
        t0 = t61.iloc[0]
        t = sub['Test_Time'].to_numpy() - t0
        m = (t >= -30) & (t <= 30)
        ax.plot(t[m], sub[ch].to_numpy()[m], color=cmap_ex(si % 10), lw=1.1, alpha=0.9,
                label=str(sid))
    ax.axvline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.6)
    ax.set_title(lbl, fontsize=10)
    ax.set_xlabel('s from onset of task 6.1')
    ax.set_ylabel('z-score')
panel_a_axes[0].legend(loc='upper left', fontsize=7)
panel_a_axes[0].text(-0.2, 1.12, 'A. Event-aligned overlay (3 exemplar subjects)',
                     transform=panel_a_axes[0].transAxes, fontsize=11, weight='bold')

# ---- Panel B: cohort-mean lag profiles vs Dawson (+2–+3 s) window
ax_b = fig.add_subplot(gs[1, :])
lags = profiles_eda_face[0].lags
mat_face = np.vstack([p.values for p in profiles_eda_face])
mat_alpha = np.vstack([p.values for p in profiles_eda_alpha])
ax_b.axvspan(2, 3, color='0.82', alpha=0.55, zorder=0, label='Dawson et al. +2–+3 s')
for mat, color, lbl in [
    (mat_face, '#2b6cb0', 'EDA vs facial non-neutral'),
    (mat_alpha, '#c26d7a', 'EDA vs frontal Alpha'),
]:
    mu = np.nanmean(mat, axis=0)
    n_fin = np.sum(~np.isnan(mat), axis=0).clip(min=1)
    se = np.nanstd(mat, axis=0) / np.sqrt(n_fin)
    ax_b.plot(lags, mu, color=color, lw=2.0, label=lbl)
    ax_b.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.2)
ax_b.axvline(0.0, color='0.25', lw=0.9, ls='--', alpha=0.75)
ax_b.axhline(0.0, color='0.25', lw=0.6, alpha=0.45)
ax_b.set_xlabel('lag (s) — positive ⇒ EDA trails the first-listed channel')
ax_b.set_ylabel('Pearson r (mean ± 95% CI across subjects)')
ax_b.set_title('B. Cohort-mean lag profile vs Dawson window', fontsize=11, weight='bold', loc='left')
ax_b.legend(loc='upper right', fontsize=8)

# ---- Panel C: aggregation-scale sensitivity (connected dots)
ax_c = fig.add_subplot(gs[2, :])
order = np.argsort(scale_df['r_frame'].to_numpy())
x_base = np.arange(len(scale_df))
scale_sorted = scale_df.iloc[order].reset_index(drop=True)
for i, row in scale_sorted.iterrows():
    color = '#4a7c59' if row['r_frame'] * row['r_task'] >= 0 else '#b03a2e'
    ax_c.plot([i, i], [row['r_frame'], row['r_task']], color=color, lw=0.9, alpha=0.8)
ax_c.scatter(x_base, scale_sorted['r_frame'], color='#2b6cb0', s=22, label='frame-level r', zorder=3)
ax_c.scatter(x_base, scale_sorted['r_task'],  color='#c26d7a', s=22, label='task-mean r',  zorder=3)
ax_c.axhline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.6)
ax_c.set_xlim(-0.5, len(scale_df) - 0.5)
ax_c.set_xticks([])
ax_c.set_xlabel(f"subjects sorted by frame-level r (n={len(scale_sorted)})")
ax_c.set_ylabel("Pearson r  (EDA vs resmasknet_happiness)")
ax_c.set_title('C. Aggregation-scale sensitivity — red segments flip sign across scales',
               fontsize=11, weight='bold', loc='left')
ax_c.legend(loc='upper left', fontsize=9)

fig.suptitle("F1 — Temporal asynchrony between EDA, facial expression, and frontal Alpha", fontsize=13)
save_figure(fig, FIGURES_DIR / 'F1_temporal_asynchrony.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 6. Carryover exploration (in-notebook only, not in F1)

Does the preceding task modulate the post-onset lag profile at task 6.1? We split the cohort
by the kind of task immediately before the emotional video (`5.5`, a self-report — so there
is no natural *high-arousal-vs-low-arousal* split here). This is therefore a weak carryover
check; we report it qualitatively to feed the RQ2 discussion in notebook 06 rather than as a
claim."""),
    ("code", """# Cohort-wide: EDA pre-onset level (last 10 s of self-report 5.5) vs post-onset peak
pre = []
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

pre, post_peak = np.asarray(pre), np.asarray(post_peak)
mask = np.isfinite(pre) & np.isfinite(post_peak)
pre_v, post_v = pre[mask], post_peak[mask]
print(f"n subjects with both pre + post values: {mask.sum()} / {len(pre)}")
print(f"mean EDA_z in 10 s preceding video: {pre_v.mean():+.2f} (std {pre_v.std():.2f})")
print(f"peak EDA_z in first 30 s of video:  {post_v.mean():+.2f} (std {post_v.std():.2f})")
if mask.sum() >= 3 and pre_v.std() > 0 and post_v.std() > 0:
    print(f"Pearson(pre, post_peak) = {np.corrcoef(pre_v, post_v)[0, 1]:+.3f}")
else:
    print('Too few finite pairs to compute the correlation.')
print('A non-zero correlation would indicate that initial-state EDA predicts reactivity '
      'during the video, i.e. carryover. This is a weak confound check — the real test '
      'lives in notebook 06.')
"""),
    ("md", """## 7. Summary — what F1 claims

Reading the panels together:

- **Panel A** shows that even in three subjects with complete sensor coverage, EDA rises
  later than frontal Alpha or facial non-neutral after the emotional video starts.
- **Panel B** overlays the **cohort-mean** lagged-correlation curves (±95% CI) for EDA vs
  facial non-neutral and EDA vs frontal Alpha, with Dawson’s **+2–+3 s** band shaded. Section
  3 pairs this figure with a simple **Dawson vs simultaneous** check (mean *r* at +2/+3 vs
  lag 0, Wilcoxon on paired differences).
- **Panel C** shows that aggregating EDA and facial happiness to task-level means produces
  correlations that (often) flip sign or change magnitude compared to frame-level — which is
  exactly what Dawson et al.'s latency prediction implies when you smear a delayed pulse
  across the rest of the task.

**What F1 does NOT claim.** We are not inferring causality, we are not controlling for
individual differences in EDA sensitivity or face-detector noise, and we are not modelling
the non-stationarity of Alpha across tasks. These limitations feed the research-question
write-up in component 3 of the entregable.
"""),
]


if __name__ == "__main__":
    out = build_notebook("01_phenomenon_1_temporal_asynchrony.ipynb", CELLS)
    print(f"wrote {out}")
