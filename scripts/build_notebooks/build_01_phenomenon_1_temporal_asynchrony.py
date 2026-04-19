"""Build notebooks/01_phenomenon_1_temporal_asynchrony.ipynb.

Mandatory Phenomenon 1: does EDA lag frontal Alpha by the +2-3 s that
Dawson, Schell & Filion (2007) and Boucsein (2012) predict?

Scope notes
-----------
* Facial channels (resmasknet / SVM) are deliberately excluded here. F2
  (notebook 02) shows the two facial classifiers disagree on the majority
  of frames, so neither can serve as a reliable timing reference.
* We do NOT pick a "best lag per subject". The cohort-level Dawson
  prediction is a single, narrow claim and we test it directly.
"""

from __future__ import annotations

from _common import build_notebook  # type: ignore[import-not-found]


CELLS: list[tuple[str, str]] = [
    ("md", """# 01 — Phenomenon 1 (mandatory): temporal asynchrony

> *Do the latency differences between EEG (~ms) and EDA (~1–3 s) generate
> patterns of (de)synchronisation that obscure real relationships between
> modalities?*

**Theoretical anchor.** Dawson, Schell & Filion (2007) and Boucsein (2012)
document that EDA peaks **+2 to +3 s after** the corresponding cortical
response. The NPFC-Test samples every modality at 1 Hz and treats each
second as simultaneous, so if EDA systematically lags frontal Alpha then
the same-second Pearson `r(EDA, Alpha)` is attenuated and cohort means
that smear that delayed pulse over a whole task can flip sign.

**Why we do not use the facial channels here.** F2 (notebook `02`) shows
that ResMaskNet and the SVM disagree on the majority of frames, including
on which class is dominant. That makes either facial channel an unreliable
timing reference for an asynchrony test, so this notebook restricts the
asynchrony analysis to the **EDA ↔ frontal Alpha** pair.

**Stimulus window.** The emotional video is task `6.1` (cohort median
duration ≈ 180 s) and is in the same protocol position for all 41
subjects. We compute a per-subject lagged cross-correlation inside that
window, then aggregate at the cohort level — there is no per-subject lag
selection, only the single Dawson prediction being tested across the
whole cohort.

This notebook produces **F1** (two-panel composite), saved at 300 dpi to
`outputs/figures/F1_temporal_asynchrony.png`.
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
    zscore_per_subject,
    task_windows,
    head_band_mask,
)
from npfc.metrics import lag_profiles_per_subject

np.random.seed(42)
set_npfc_style()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
    ("md", """## 1. Load, derive frontal Alpha, and per-subject z-score

* **EDA** → z-scored per subject.
* **Alpha_frontal** = mean of `Alpha_AF7` and `Alpha_AF8` (frontal-Alpha is
  where the affective-attention literature places most of the modulation).
  We z-score it per subject as well.

We do **not** derive any facial channel here — see the note above and F2.
"""),
    ("code", """df = load_full_database()

df['Alpha_frontal'] = df[['Alpha_AF7', 'Alpha_AF8']].mean(axis=1)

CHANNELS_FOR_Z = ['EDA', 'Alpha_frontal']
df = zscore_per_subject(df, CHANNELS_FOR_Z)
print(f"df shape: {df.shape}")
print(df[[c + '_z' for c in CHANNELS_FOR_Z]].describe().round(2))
"""),
    ("md", """## 2. Pick exemplar subjects for the event-aligned overlay

Criteria for Panel A: (a) `HeadBandOn == 1` for ≥ 80 % of task `6.1` (clean
EEG), (b) non-degenerate `EDA_z` and `Alpha_frontal_z` over the window. We
keep up to three subjects, sorted by head-band coverage."""),
    ("code", """task61 = task_windows(df, '6.1', pad_s=30)

qa = (
    task61.assign(_head=head_band_mask(task61).astype(int))
    .groupby('Subject_ID')
    .agg(head_cov=('_head', 'mean'),
         eda_std=('EDA_z', 'std'),
         alpha_std=('Alpha_frontal_z', 'std'))
    .reset_index()
    .sort_values(['head_cov', 'alpha_std'], ascending=False)
)
print(qa.head(10).to_string(index=False))

clean = qa.loc[
    (qa['head_cov'] >= 0.80)
    & (qa['eda_std'] > 0)
    & (qa['alpha_std'] > 0)
].head(3)
exemplars = clean['Subject_ID'].tolist()
print('Chosen exemplars:', exemplars)
"""),
    ("md", """## 3. Cohort-level Dawson test (EDA ↔ frontal Alpha)

For every subject we compute the lagged Pearson correlation between
frontal Alpha and EDA inside task `6.1`, with `x = Alpha_frontal_z` and
`y = EDA_z`. Following the convention in `npfc.metrics.lagged_xcorr`,
positive lags mean **EDA trails Alpha** — exactly the direction Dawson
predicts.

We do **not** pick a best lag per subject (per-subject argmax over a
21-bin grid is dominated by chance peaks at this sample size, and asking
"where is each subject's peak?" is a different question from "does the
cohort behave the way Dawson predicts?"). Instead we read the same lag
profile in two ways:

1. **Cohort-mean lag profile** (used in §5 / Panel B) with a 95 % CI to
   show where the average Pearson `r` is largest.
2. **Per-subject paired test (Wilcoxon, one-sided).** For each subject we
   take the mean of `r` in the Dawson window `[+2, +3] s` and compare it
   with `r` at lag 0. Dawson's prediction is `mean(r_Dawson) > r_lag0`."""),
    ("code", """MAX_LAG     = 10
DAWSON_LO   = 2  # seconds
DAWSON_HI   = 3  # seconds

profiles_eda_alpha = lag_profiles_per_subject(
    task61, x_col='Alpha_frontal_z', y_col='EDA_z', max_lag=MAX_LAG,
)

lags = profiles_eda_alpha[0].lags
mat  = np.vstack([p.values for p in profiles_eda_alpha])  # subjects × lags

idx_zero   = int(np.where(lags == 0)[0][0])
idx_dawson = np.where((lags >= DAWSON_LO) & (lags <= DAWSON_HI))[0]

r_lag0   = mat[:, idx_zero]
r_dawson = np.nanmean(mat[:, idx_dawson], axis=1)

paired = pd.DataFrame({
    'Subject_ID': [p.subject_id for p in profiles_eda_alpha],
    'r_lag0':    r_lag0,
    'r_dawson':  r_dawson,
}).dropna(subset=['r_lag0', 'r_dawson'])
paired['delta'] = paired['r_dawson'] - paired['r_lag0']

n_subj = len(paired)
delta  = paired['delta'].to_numpy()

print(f"n subjects with both r_lag0 and r_dawson finite: {n_subj}/{len(profiles_eda_alpha)}")
print()
print(f"r at lag 0      : mean {paired['r_lag0'].mean():+.3f}  median {paired['r_lag0'].median():+.3f}  std {paired['r_lag0'].std():.3f}")
print(f"r in +{DAWSON_LO}..+{DAWSON_HI} s   : mean {paired['r_dawson'].mean():+.3f}  median {paired['r_dawson'].median():+.3f}  std {paired['r_dawson'].std():.3f}")
print(f"per-subject delta (Dawson − lag0): mean {delta.mean():+.3f}  median {np.median(delta):+.3f}")
print(f"  fraction of subjects with delta > 0: {(delta > 0).mean():.0%}  ({int((delta > 0).sum())}/{n_subj})")

if n_subj >= 8:
    res = stats.wilcoxon(delta, alternative='greater', zero_method='wilcox')
    print(f"  Wilcoxon (delta > 0): W={res.statistic:.0f}  p={res.pvalue:.4f}")
else:
    print("  (too few paired subjects to run the Wilcoxon test)")

# Where does the cohort-mean lag profile actually peak?
mu = np.nanmean(mat, axis=0)
peak_lag = int(lags[int(np.nanargmax(mu))])
peak_r   = float(np.nanmax(mu))
print()
print(f"Cohort-mean lag profile peaks at lag {peak_lag:+d} s  (r={peak_r:+.3f})")
print(f"Dawson prediction window is [+{DAWSON_LO}, +{DAWSON_HI}] s.")
"""),
    ("md", """### Reading the test

* **`delta = r_dawson − r_lag0`** is the per-subject quantity. If Dawson's
  +2–3 s prediction holds, this should be positive on average — frontal
  Alpha at time `t` correlates with EDA at time `t + 2..3 s` *more
  strongly* than with EDA at time `t` itself.
* The Wilcoxon is one-sided (`delta > 0`) so a small `p` directly supports
  the prediction; a large `p` means we cannot reject "no Dawson-style
  shift at the cohort level".
* The peak of the cohort-mean profile is reported as a sanity check on
  direction: we want it on the positive side and ideally inside or close
  to the Dawson window."""),
    ("md", """## 4. Compose Figure F1 (two-panel composite)

* **Panel A** — event-aligned overlay around the onset of task `6.1` for
  the exemplar subjects. EDA on the left, frontal Alpha on the right; the
  vertical dashed line marks the video onset.
* **Panel B** — cohort-mean lagged correlation profile `r(Alpha → EDA)`
  with a 95 % CI shaded around it, plus the Dawson `[+2, +3] s` window
  highlighted. The Wilcoxon `p`-value from §3 is annotated on the panel.
"""),
    ("code", """plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.55, wspace=0.30,
                      left=0.07, right=0.98, top=0.91, bottom=0.10)

# ---- Panel A: event-aligned overlay (EDA on left, Alpha on right)
panel_a_axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
channels = [('EDA_z', 'EDA (z)'),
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
        ax.plot(t[m], sub[ch].to_numpy()[m], color=cmap_ex(si % 10), lw=1.2, alpha=0.9,
                label=str(sid))
    ax.axvline(0.0, color='0.2', lw=0.8, ls='--', alpha=0.6)
    ax.set_title(lbl, fontsize=10)
    ax.set_xlabel('s from onset of task 6.1')
    ax.set_ylabel('z-score')
panel_a_axes[0].legend(loc='upper left', fontsize=7, title='subject')
panel_a_axes[0].text(-0.18, 1.12, 'A. Event-aligned overlay (exemplar subjects)',
                     transform=panel_a_axes[0].transAxes, fontsize=11, weight='bold')

# ---- Panel B: cohort-mean Alpha→EDA lag profile + Dawson band
ax_b = fig.add_subplot(gs[1, :])
n_fin = np.sum(~np.isnan(mat), axis=0).clip(min=1)
mu    = np.nanmean(mat, axis=0)
se    = np.nanstd(mat, axis=0) / np.sqrt(n_fin)
ax_b.axvspan(DAWSON_LO, DAWSON_HI, color='0.82', alpha=0.55, zorder=0,
             label=f'Dawson +{DAWSON_LO}..+{DAWSON_HI} s')
ax_b.plot(lags, mu, color='#c26d7a', lw=2.0, label='cohort-mean r')
ax_b.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color='#c26d7a', alpha=0.22,
                  label='95% CI across subjects')
ax_b.axvline(0.0, color='0.25', lw=0.9, ls='--', alpha=0.75)
ax_b.axhline(0.0, color='0.25', lw=0.6, alpha=0.45)
ax_b.set_xlabel('lag (s) — positive ⇒ EDA trails frontal Alpha')
ax_b.set_ylabel('Pearson r (mean ± 95% CI across subjects)')
ax_b.set_title('B. Cohort-mean lag profile, EDA vs frontal Alpha (task 6.1)',
               fontsize=11, weight='bold', loc='left')
ax_b.legend(loc='upper right', fontsize=8)

# Annotate the Wilcoxon test result on the panel.
if n_subj >= 8:
    res = stats.wilcoxon(delta, alternative='greater', zero_method='wilcox')
    txt = (f"Wilcoxon: r(+{DAWSON_LO}..+{DAWSON_HI}s) > r(lag 0)\\n"
           f"n={n_subj}  W={res.statistic:.0f}  p={res.pvalue:.3f}\\n"
           f"% subjects with delta>0: {(delta > 0).mean():.0%}")
    ax_b.text(0.02, 0.97, txt, transform=ax_b.transAxes, fontsize=8,
              va='top', ha='left',
              bbox=dict(facecolor='white', edgecolor='0.6', alpha=0.85, boxstyle='round,pad=0.35'))

fig.suptitle("F1 — Temporal asynchrony between EDA and frontal Alpha", fontsize=13)
save_figure(fig, FIGURES_DIR / 'F1_temporal_asynchrony.png')
plt.rcParams['figure.constrained_layout.use'] = True
plt.show()
"""),
    ("md", """## 5. Carryover exploration (in-notebook only, not in F1)

Quick confound check: does the pre-onset EDA level predict the post-onset
peak EDA? A non-trivial correlation would suggest baseline carryover into
the video response, which would matter for any later mediation /
regression analysis. Reported qualitatively here to feed the discussion
in notebook `06`."""),
    ("code", """pre = []
post_peak = []
for sid, sub in df.groupby('Subject_ID'):
    sub = sub.sort_values('Test_Time')
    t61 = sub.loc[sub['Task_Num'] == '6.1', 'Test_Time']
    if t61.empty:
        continue
    t0 = t61.iloc[0]
    pre_window  = sub.loc[(sub['Test_Time'] >= t0 - 10) & (sub['Test_Time'] < t0), 'EDA_z']
    post_window = sub.loc[(sub['Test_Time'] >= t0)      & (sub['Test_Time'] <= t0 + 30), 'EDA_z']
    if len(pre_window) >= 3 and len(post_window) >= 3:
        pre.append(pre_window.mean())
        post_peak.append(post_window.max())

pre, post_peak = np.asarray(pre), np.asarray(post_peak)
mask = np.isfinite(pre) & np.isfinite(post_peak)
pre_v, post_v = pre[mask], post_peak[mask]
print(f"n subjects with both pre + post values: {mask.sum()} / {len(pre)}")
print(f"mean EDA_z in 10 s preceding video: {pre_v.mean():+.2f} (std {pre_v.std():.2f})")
print(f"peak EDA_z in first 30 s of video : {post_v.mean():+.2f} (std {post_v.std():.2f})")
if mask.sum() >= 3 and pre_v.std() > 0 and post_v.std() > 0:
    print(f"Pearson(pre, post_peak) = {np.corrcoef(pre_v, post_v)[0, 1]:+.3f}")
else:
    print('Too few finite pairs to compute the correlation.')
"""),
    ("md", """## 6. Summary — what F1 claims

* **One question, one test.** Does EDA lag frontal Alpha by the +2 to +3 s
  predicted by Dawson, Schell & Filion (2007) / Boucsein (2012)? Answered
  cohort-wide with a one-sided Wilcoxon on per-subject
  `r(+2..+3 s) − r(lag 0)`, plus the cohort-mean lag profile in Panel B
  as a visual sanity check.
* **No facial channel.** F2 (notebook `02`) shows ResMaskNet and the SVM
  disagree on the majority of frames; using either as a timing reference
  here would import that disagreement into the asynchrony estimate.
* **No per-subject best-lag picking.** The 21-bin per-subject argmax is
  dominated by chance peaks at this sample size, so we read the same
  per-subject lag profiles only at the cohort level.

**Limitations.** We do not infer causality, do not control for individual
differences in EDA sensitivity, and do not model the non-stationarity of
Alpha across tasks. The cohort-mean profile averages over very different
subjects — a non-significant Wilcoxon is consistent with "Dawson's effect
is heterogeneous in this sample" rather than "Dawson is wrong". These
limitations feed the research-question write-up in component 3 of the
entregable.
"""),
]


if __name__ == "__main__":
    out = build_notebook("01_phenomenon_1_temporal_asynchrony.ipynb", CELLS)
    print(f"wrote {out}")
