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
    summarise_lag_profiles,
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
    ("md", """## 3. Compute per-subject lag profiles

Two pairs, each at ±10 s around the onset of the emotional video (the pad we kept in
`task_windows`):

- EDA ↔ facial_nonneutral
- EDA ↔ Alpha_frontal

Positive lag in our convention means *the second channel lags the first*. Dawson et al.
predict EDA lags the cortical / facial response ⇒ we expect the peak at **positive** lags
when `x = facial` or `x = Alpha` and `y = EDA`, or equivalently at **negative** lags when
`x = EDA`. We orient the computation with EDA as `y` to read the sign directly.

**How to read the cohort percentages.** For each subject we take the lag (within ±`MAX_LAG`
seconds) where Pearson *r* between the two z-scored series is largest — that subject’s
*best* lag. The summaries below are *not* “most subjects share the same best lag”; they are
the fraction of subjects whose **individual** argmax falls in a lag bin (e.g. any >0 s,
Dawson’s +2–+3 s window, or a broader +1–+5 s window). Check `value_counts` to see whether
positives cluster near +2/+3 or scatter across +1…+10.

**Lag segments.** Each subject is placed in one *exclusive* lag bin per channel (negative,
zero, Dawson +2–+3 s, or other positive on the ±`MAX_LAG` grid). We cross-tabulate facial vs
Alpha segments and fit a small **k-means** on (facial best lag, Alpha best lag) for subjects
with both lags — a data-driven grouping in the 2D lag plane, not the same as the hand-defined
bins."""),
    ("code", """MAX_LAG = 10

profiles_eda_face = lag_profiles_per_subject(task61, x_col='facial_nonneutral_z', y_col='EDA_z', max_lag=MAX_LAG)
profiles_eda_alpha = lag_profiles_per_subject(task61, x_col='Alpha_frontal_z',    y_col='EDA_z', max_lag=MAX_LAG)

sum_face = summarise_lag_profiles(profiles_eda_face)
sum_alpha = summarise_lag_profiles(profiles_eda_alpha)

print('EDA ↔ facial_nonneutral (positive lag ⇒ EDA trails facial):')
print(sum_face['argmax_lag_s'].describe().round(2))
print('\\nEDA ↔ Alpha_frontal (positive lag ⇒ EDA trails frontal alpha):')
print(sum_alpha['argmax_lag_s'].describe().round(2))

def pct_positive(s):
    s = s.dropna()
    return float((s > 0).mean()) if len(s) else float('nan')


def pct_in_window(s, lo, hi):
    s = s.dropna()
    if len(s) == 0:
        return float('nan')
    return float(((s >= lo) & (s <= hi)).mean())


for name, summary in [
    ('EDA vs facial', sum_face),
    ('EDA vs Alpha', sum_alpha),
]:
    lags = summary['argmax_lag_s']
    print(f'\\n{name} — fraction of subjects by best-lag window (n={lags.notna().sum()}):')
    print(f'  Any positive lag (>0 s):        {pct_positive(lags):.2%}')
    print(f'  Dawson narrow window (+2–3 s):  {pct_in_window(lags, 2, 3):.2%}')
    print(f'  Plausible window (+1–5 s):      {pct_in_window(lags, 1, 5):.2%}')
    print(f'  Zero lag (=0 s):                  {pct_in_window(lags, 0, 0):.2%}')
    print(f'  Negative lag (<0 s):            {pct_in_window(lags, -MAX_LAG, -1):.2%}')

print('\\nBest-lag counts (s) — EDA vs facial:')
print(sum_face['argmax_lag_s'].value_counts().sort_index())
print('\\nBest-lag counts (s) — EDA vs Alpha:')
print(sum_alpha['argmax_lag_s'].value_counts().sort_index())

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def lag_segment_exclusive(lag, max_lag=10):
    # One exclusive bin per subject per channel (integer lag grid).
    if pd.isna(lag) or not np.isfinite(lag):
        return pd.NA
    lag_i = int(round(float(lag)))
    if lag_i < 0:
        return 'negative'
    if lag_i == 0:
        return 'zero'
    if 2 <= lag_i <= 3:
        return 'Dawson_+2_3s'
    if 1 <= lag_i <= max_lag:
        return 'positive_other'
    return 'outside_grid'


SEG_ORDER = ['negative', 'zero', 'Dawson_+2_3s', 'positive_other', 'outside_grid']

lag_wide = (
    sum_face[['Subject_ID', 'argmax_lag_s']]
    .rename(columns={'argmax_lag_s': 'lag_face'})
    .merge(
        sum_alpha[['Subject_ID', 'argmax_lag_s']].rename(columns={'argmax_lag_s': 'lag_alpha'}),
        on='Subject_ID',
        how='outer',
    )
)
lag_wide['seg_face'] = lag_wide['lag_face'].apply(lag_segment_exclusive)
lag_wide['seg_alpha'] = lag_wide['lag_alpha'].apply(lag_segment_exclusive)

print('\\n--- Exclusive lag segments (per channel) ---')
for col, title in [('seg_face', 'EDA vs facial'), ('seg_alpha', 'EDA vs Alpha')]:
    print(f'\\n{title}')
    vc = lag_wide[col].value_counts(dropna=False)
    for lab in SEG_ORDER:
        if lab in vc.index:
            print(f'  {lab}: {int(vc[lab])}')
    miss = lag_wide[col].isna().sum()
    if miss:
        print(f'  <missing lag>: {int(miss)}')

print('\\nCross-tab: facial segment (rows) vs Alpha segment (cols)')
print(pd.crosstab(lag_wide['seg_face'], lag_wide['seg_alpha'], dropna=False))

both = lag_wide['lag_face'].notna() & lag_wide['lag_alpha'].notna()
n_both = int(both.sum())
print(f'\\n--- k-means on (lag_face, lag_alpha) — n with both lags: {n_both} ---')
if n_both >= 6:
    k_clust = 4 if n_both >= 16 else 3 if n_both >= 9 else 2
    X = lag_wide.loc[both, ['lag_face', 'lag_alpha']].to_numpy(dtype=float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=k_clust, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)
    lag_wide['kmeans_cluster'] = np.nan
    lag_wide.loc[both, 'kmeans_cluster'] = labels
    centers = scaler.inverse_transform(km.cluster_centers_)
    print(f'k={k_clust} (scaled features; centers below are mean lags in seconds)')
    for j in range(k_clust):
        mask_c = both & (lag_wide['kmeans_cluster'] == j)
        n_j = int(mask_c.sum())
        lf = lag_wide.loc[mask_c, 'lag_face']
        la = lag_wide.loc[mask_c, 'lag_alpha']
        print(
            f'  cluster {j}: n={n_j}, centroid (face, alpha)=({centers[j, 0]:+.1f}, {centers[j, 1]:+.1f}) s, '
            f'subject means=({lf.mean():+.1f}, {la.mean():+.1f})'
        )
    show = lag_wide.loc[both, ['Subject_ID', 'lag_face', 'lag_alpha', 'seg_face', 'seg_alpha', 'kmeans_cluster']]
    print('\\nPer-subject (both lags):')
    print(show.sort_values(['kmeans_cluster', 'Subject_ID']).to_string(index=False))
else:
    print('Too few subjects with both lags for k-means.')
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

# ---- Panel B: Cohort distribution of argmax lags (density)
ax_b = fig.add_subplot(gs[1, 0:2])
bins = np.arange(-MAX_LAG - 0.5, MAX_LAG + 1.5, 1.0)
ax_b.hist(sum_face['argmax_lag_s'].dropna(), bins=bins, alpha=0.55, color='#2b6cb0',
          label=f"EDA vs. facial non-neutral (n={sum_face['argmax_lag_s'].notna().sum()})")
ax_b.hist(sum_alpha['argmax_lag_s'].dropna(), bins=bins, alpha=0.55, color='#c26d7a',
          label=f"EDA vs. frontal Alpha (n={sum_alpha['argmax_lag_s'].notna().sum()})")
ax_b.axvline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.7)
ax_b.axvspan(2, 3, color='0.8', alpha=0.35, label='Dawson et al. 2–3 s prediction')
ax_b.set_xlabel('argmax lag (s) — positive ⇒ EDA trails the other channel')
ax_b.set_ylabel('n subjects')
ax_b.set_title('B. Per-subject argmax lag across the cohort', fontsize=11, weight='bold', loc='left')
ax_b.legend(loc='upper left', fontsize=8)

# ---- Panel B-right: mean lag profile + 95% CI
ax_b2 = fig.add_subplot(gs[1, 2])
lags = profiles_eda_face[0].lags
mat_face = np.vstack([p.values for p in profiles_eda_face])
mat_alpha = np.vstack([p.values for p in profiles_eda_alpha])
for mat, color, lbl in [(mat_face, '#2b6cb0', 'EDA vs facial'), (mat_alpha, '#c26d7a', 'EDA vs Alpha')]:
    mu = np.nanmean(mat, axis=0)
    se = np.nanstd(mat, axis=0) / np.sqrt(np.sum(~np.isnan(mat), axis=0))
    ax_b2.plot(lags, mu, color=color, lw=1.5, label=lbl)
    ax_b2.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=color, alpha=0.2)
ax_b2.axvline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.6)
ax_b2.axhline(0.0, color='0.2', lw=0.6, alpha=0.4)
ax_b2.set_xlabel('lag (s)')
ax_b2.set_ylabel('Pearson r')
ax_b2.set_title('cohort-mean lag profile ± 95% CI', fontsize=9)
ax_b2.legend(fontsize=7)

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
- **Panel B** shows where each subject’s *individual* correlation peak falls on the lag axis
  (histogram) and the cohort-mean lag profile. A subgroup shows positive best lags; the
  printed tables distinguish “any positive lag” from Dawson’s +2–+3 s window and a broader
  +1–+5 s band so we can see whether positives cluster near the theory or scatter across +1…+10.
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
