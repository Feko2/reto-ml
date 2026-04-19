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
    ("md", """## 3. Per-subject lag at **task transitions**

We previously searched for a *best lag per subject* over the full task `6.1` window. That
test was noisy: the emotional video contains many small affective events, the per-subject
argmax over a 21-bin grid easily lands on chance peaks, and clustering subjects by their
argmax mostly recovered the noise. We replace that exploration with a more direct test of
Dawson's latency hypothesis using **task transitions** as natural step events.

Two transitions early in the protocol bracket large, well-defined changes in arousal /
cognitive load and are present (in the same order) for **all 41 subjects**:

- `2.1 → 2.2`  meditation → meditation self-report  (a small attentional bump),
- `2.2 → 3.1`  meditation self-report → math       (a large arousal / cognitive-load step).

For each subject and each transition we measure, per modality, the **onset latency**:
the first time after the transition (`t = 0`) at which the z-scored signal departs from
its pre-onset baseline by ≥ 1 SD and stays above for ≥ 2 s within a 20 s window. We then
look at per-subject pairwise differences `lat(EDA) − lat(facial)` and `lat(EDA) − lat(Alpha)`.
Dawson, Schell & Filion (2007) and Boucsein (2012) predict EDA should depart roughly
**+2 to +3 s after** the facial / cortical channels.

(We still compute the cohort lag profiles inside task `6.1` here — Panel B in §5 reuses
them as a complementary cohort-level view.)"""),
    ("code", """from scipy.stats import wilcoxon

MAX_LAG = 10
DAWSON_LO, DAWSON_HI = 2, 3  # seconds (1 Hz → lag in seconds)

# Cohort lag profiles inside task 6.1 are kept for Panel B in §5.
profiles_eda_face = lag_profiles_per_subject(task61, x_col='facial_nonneutral_z', y_col='EDA_z', max_lag=MAX_LAG)
profiles_eda_alpha = lag_profiles_per_subject(task61, x_col='Alpha_frontal_z',    y_col='EDA_z', max_lag=MAX_LAG)

# ----------------------------------------------------------------------------
# Per-subject onset latencies at task transitions
# ----------------------------------------------------------------------------
TRANSITIONS = [
    ('meditation→selfreport', '2.1', '2.2'),
    ('selfreport→math',       '2.2', '3.1'),
]
PRE_S        = 8     # seconds of prev_task used as baseline (2.2 is short, ~26 s)
POST_S       = 20    # seconds of next_task scanned for departure
THRESH_K     = 1.0   # |z - baseline_mean| must exceed THRESH_K * baseline_sd
SUSTAINED_S  = 2     # threshold must hold for SUSTAINED_S consecutive seconds
CHANNELS = [
    ('EDA_z',                'EDA'),
    ('facial_nonneutral_z',  'facial'),
    ('Alpha_frontal_z',      'Alpha'),
]


def first_sustained_departure(t_rel, x, base, base_sd, thresh, sustained_s):
    if base_sd is None or not np.isfinite(base_sd) or base_sd < 1e-6:
        return float('nan')
    above = np.abs(x - base) >= thresh * base_sd
    run_len = 0
    run_start_t: float | None = None
    for ti, hit in zip(t_rel, above):
        if hit:
            if run_len == 0:
                run_start_t = float(ti)
            run_len += 1
            if run_len >= sustained_s and run_start_t is not None:
                return run_start_t
        else:
            run_len = 0
            run_start_t = None
    return float('nan')


def latency_for_transition(sub, prev_task, next_task, ch, *, pre_s, post_s, thresh_k, sustained_s):
    sub = sub.sort_values('Test_Time')
    t = sub['Test_Time'].to_numpy()
    x = sub[ch].to_numpy(dtype=float)
    task_arr = sub['Task_Num'].to_numpy()
    next_mask = task_arr == next_task
    if not next_mask.any():
        return float('nan')
    onset = float(t[next_mask][0])
    pre_mask  = (task_arr == prev_task) & (t >= onset - pre_s) & (t < onset)
    post_mask = next_mask & (t >= onset) & (t <= onset + post_s)
    if pre_mask.sum() < 3 or post_mask.sum() < 3:
        return float('nan')
    pre_x = x[pre_mask]
    pre_x = pre_x[~np.isnan(pre_x)]
    if pre_x.size < 3:
        return float('nan')
    base_sd = float(pre_x.std())
    if not np.isfinite(base_sd) or base_sd < 1e-6:
        return float('nan')
    return first_sustained_departure(
        t_rel=(t[post_mask] - onset),
        x=x[post_mask],
        base=float(pre_x.mean()),
        base_sd=base_sd,
        thresh=thresh_k,
        sustained_s=sustained_s,
    )


records: list[dict] = []
for sid, sub in df.groupby('Subject_ID', sort=False):
    for label, prev_t, next_t in TRANSITIONS:
        rec: dict = {'Subject_ID': sid, 'transition': label, 'prev_task': prev_t, 'next_task': next_t}
        for ch_col, ch_lbl in CHANNELS:
            rec[f'lat_{ch_lbl}'] = latency_for_transition(
                sub, prev_t, next_t, ch_col,
                pre_s=PRE_S, post_s=POST_S, thresh_k=THRESH_K, sustained_s=SUSTAINED_S,
            )
        records.append(rec)

trans_lat = pd.DataFrame(records)
trans_lat['dlat_EDA_minus_face']  = trans_lat['lat_EDA'] - trans_lat['lat_facial']
trans_lat['dlat_EDA_minus_alpha'] = trans_lat['lat_EDA'] - trans_lat['lat_Alpha']

print('Per-modality onset latency (s after task onset) — median ± IQR across subjects:')
for label, prev_t, next_t in TRANSITIONS:
    sub = trans_lat[trans_lat['transition'] == label]
    print(f'\\n  {label}  ({prev_t} → {next_t})')
    for _, ch_lbl in CHANNELS:
        vals = sub[f'lat_{ch_lbl}'].dropna()
        if vals.empty:
            print(f'    lat_{ch_lbl:6s}: n=0')
            continue
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        n_resp = int(vals.size)
        n_total = int(sub.shape[0])
        print(f'    lat_{ch_lbl:6s}: responders n={n_resp}/{n_total}  '
              f'median {med:+.1f}s  IQR [{q1:+.1f}, {q3:+.1f}]')

print('\\nPer-subject Δlatency (EDA − other channel), in seconds.')
print('Dawson predicts EDA should trail facial / cortical responses by roughly +2 to +3 s.\\n')
for label, _, _ in TRANSITIONS:
    sub = trans_lat[trans_lat['transition'] == label]
    print(f'  {label}')
    for col, name in [('dlat_EDA_minus_face',  'EDA − facial'),
                      ('dlat_EDA_minus_alpha', 'EDA − Alpha ')]:
        v = sub[col].dropna()
        n = int(v.size)
        if n == 0:
            print(f'    {name}: n=0 paired')
            continue
        med = float(np.median(v))
        positive  = float((v > 0).mean())
        in_window = float(((v >= DAWSON_LO) & (v <= DAWSON_HI)).mean())
        print(f'    {name}: n={n:>2d}  median {med:+.1f}s  '
              f'%>0={positive:.0%}  %∈[+{DAWSON_LO},+{DAWSON_HI}s]={in_window:.0%}')
        if n >= 8:
            res = wilcoxon(v, alternative='greater', zero_method='wilcox')
            print(f'              Wilcoxon (Δ > 0):  W={res.statistic:.0f}, p={res.pvalue:.4f}')
"""),
    ("md", """### 3.1 Per-subject scatter

Each dot is one subject at one transition. *x* is the latency of the faster channel
(facial non-neutral or frontal Alpha), *y* is the EDA latency. Dots **above the diagonal**
are subjects for whom EDA arrived later than the cortical / facial response — the Dawson
prediction. The shaded band marks the predicted +2 to +3 s offset relative to the diagonal."""),
    ("code", """fig, axes = plt.subplots(1, len(TRANSITIONS), figsize=(5.0 * len(TRANSITIONS), 4.2),
                         sharex=True, sharey=True)
if len(TRANSITIONS) == 1:
    axes = [axes]

for ax, (label, prev_t, next_t) in zip(axes, TRANSITIONS):
    sub = trans_lat[trans_lat['transition'] == label]
    lo, hi = -1, POST_S + 1
    # Diagonal + Dawson band parallel to it.
    ax.plot([lo, hi], [lo, hi], color='0.4', lw=0.9, ls='--', label='same latency')
    ax.fill_between([lo, hi], [lo + DAWSON_LO, hi + DAWSON_LO], [lo + DAWSON_HI, hi + DAWSON_HI],
                    color='0.85', alpha=0.65, zorder=0, label=f'Dawson +{DAWSON_LO}–+{DAWSON_HI} s')
    ax.scatter(sub['lat_facial'], sub['lat_EDA'],
               s=34, color='#2b6cb0', alpha=0.78, edgecolor='white', label='vs facial')
    ax.scatter(sub['lat_Alpha'],  sub['lat_EDA'],
               s=34, color='#c26d7a', alpha=0.78, edgecolor='white', label='vs Alpha')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('latency of facial / Alpha (s)')
    ax.set_ylabel('EDA latency (s)')
    ax.set_title(f'{label}  ({prev_t} → {next_t})', fontsize=10)
axes[0].legend(loc='upper left', fontsize=8)
fig.suptitle('Per-subject onset latencies at task transitions — above the diagonal ⇒ EDA later',
             fontsize=11)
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
  facial non-neutral and EDA vs frontal Alpha inside task `6.1`, with Dawson's **+2–+3 s**
  band shaded. Section 3 pairs this with a more decisive per-subject test at the
  `2.1 → 2.2` and `2.2 → 3.1` task transitions, where the timing of each modality's
  onset can be measured directly against a known step event.
- **Panel C** shows that aggregating EDA and facial happiness to task-level means produces
  correlations that (often) flip sign or change magnitude compared to frame-level — which is
  exactly what Dawson et al.'s latency prediction implies when you smear a delayed pulse
  across the rest of the task.

**What F1 does NOT claim.** We are not inferring causality, we are not controlling for
individual differences in EDA sensitivity or face-detector noise, and we are not modelling
the non-stationarity of Alpha across tasks. The transition-based latency in §3 also does
not separate genuinely *non-responding* subjects from those with sub-threshold responses;
NaN latencies should be read as "no sustained departure ≥ 1 SD within 20 s", not as
evidence of absence. These limitations feed the research-question write-up in component 3
of the entregable.
"""),
]


if __name__ == "__main__":
    out = build_notebook("01_phenomenon_1_temporal_asynchrony.ipynb", CELLS)
    print(f"wrote {out}")
