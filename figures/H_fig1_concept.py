# Cell H (paper 2): Fig 1 with REAL scores in panel A (regression model, seed 0, two held-out datasets) and the method schematic in panel B. CPU only, ~1 min.
import os, numpy as np
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import matplotlib
if 'google.colab' not in str(globals().get('get_ipython', lambda: '')()): matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets'); SC = os.environ.get('PILOT_SCORES', f'{ROOT}/pldg_scores'); OUT = f'{ROOT}/figures_paper2'; os.makedirs(OUT, exist_ok=True)
TG = os.environ.get('PILOT_TG', 'EyePACS,Messidor2').split(','); SFX = os.environ.get('PILOT_SFX', ''); ARM = 'REG'; SEED = 0
plt.rcParams.update({'font.size': 9, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False})
GC = ['#2c7bb6', '#abd9e9', '#e6e6a0', '#fdae61', '#d7191c']; NOM = np.array([.5, 1.5, 2.5, 3.5])

def qwk(y, p, K=5):
    O = np.zeros((K, K)); np.add.at(O, (y, p), 1); W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (W * E).sum(); return float(1 - (W * O).sum() / den) if den > 0 else 0.0
def fit_cuts(s, y, iters=3, grid=60):   # best cut-points for this dataset (uses its labels; for illustration only)
    cuts = np.quantile(s, [.4, .65, .8, .9]).astype(float); lo, hi = s.min() - 1e-6, s.max() + 1e-6
    for _ in range(iters):
        for k in range(4):
            a = cuts[k - 1] if k > 0 else lo; b = cuts[k + 1] if k < 3 else hi; best, bv = cuts[k], -9
            for c in np.linspace(a, b, grid):
                cc = cuts.copy(); cc[k] = c; v = qwk(y, np.digitize(s, cc))
                if v > bv: bv, best = v, c
            cuts[k] = best
    return cuts

fig = plt.figure(figsize=(12.5, 4.9)); gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=.1)
sub = gs[0].subgridspec(1, len(TG), wspace=.08); rng = np.random.RandomState(0); BW = 0.12   # fixed smoothing (score units) for every grade
for r, tg in enumerate(TG):
    d = np.load(f'{SC}/{ARM}_{tg}_s{SEED}{SFX}.npz'); s, y = d['s'].astype(float), d['y'].astype(int)
    pred = np.digitize(s, NOM); bias = float(pred.mean() - y.mean()); oc = fit_cuts(s, y)
    lo, hi = np.percentile(s, [.3, 99.7]); x = np.linspace(min(lo, -.6), max(hi, 4.6), 500); ax = fig.add_subplot(sub[r])
    for g in range(5):
        v = s[y == g]; off = (4 - g) * 1.0
        if len(v) < 5: continue
        if len(v) > 4000: v = rng.choice(v, 4000, replace=False)
        k = gaussian_kde(v, bw_method=BW / max(v.std(ddof=1), 1e-6))(x); ax.fill_between(x, off, off + .92 * k / k.max(), color=GC[g], alpha=.9, lw=0); ax.plot(x, off + .92 * k / k.max(), color='#444', lw=.5)
        ax.plot([np.median(s[y == g])] * 2, [off, off + .92], color='#222', lw=1.0)
    for c in NOM: ax.axvline(c, color='k', lw=1.3)
    for c in oc: ax.axvline(c, color='#d62728', lw=1.3, ls='--')
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(-.05, 5); ax.set_yticks([(4 - g) + .4 for g in range(5)]); ax.set_yticklabels([f'grade {g}' for g in range(5)] if r == 0 else [])
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.set_title(f"Held out: {tg.replace('Messidor2', 'Messidor-2')}\nmean predicted minus true grade = {bias:+.2f}", fontsize=9, loc='left'); ax.set_xlabel('model score (regression output)')
    if r == len(TG) - 1:
        h = [Line2D([0], [0], color='k', lw=1.3), Line2D([0], [0], color='#d62728', lw=1.3, ls='--'), Line2D([0], [0], color='#222', lw=1.0)]
        ax.legend(h, ['nominal cut-points (0.5, 1.5, 2.5, 3.5)', 'best cut-points for this dataset', 'median of the grade'], ncol=3, frameon=False, fontsize=7.5, loc='upper right', bbox_to_anchor=(1.02, -.2), columnspacing=1.2, handlelength=1.6)
fig.text(.125, .97, 'A  Measured: nominal and best cut-points differ, and the bias follows the dataset', fontsize=10.5, weight='bold')
ax = fig.add_subplot(gs[1]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
def box(x0, y0, w_, h, txt, fc, fs=8.5):
    ax.add_patch(FancyBboxPatch((x0, y0), w_, h, boxstyle='round,pad=0.04,rounding_size=0.15', fc=fc, ec='#333', lw=1, zorder=3)); ax.text(x0 + w_ / 2, y0 + h / 2, txt, ha='center', va='center', fontsize=fs, zorder=4)
def arr(a, b, c='#333', ls='-'): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=1.2, color=c, ls=ls, zorder=2))
box(.1, 7.6, 1.9, 1.5, 'fundus\nimage', '#f2f2f2'); box(2.7, 7.6, 2.3, 1.5, 'ViT-B/16\nstudent', '#cfe5f7'); box(5.7, 7.6, 1.7, 1.5, 'score\ns', '#fde6c8')
box(.1, 4.4, 3.5, 1.7, 'learned shared\ncut-points\nc1 < c2 < c3 < c4', '#e4f2dc'); box(5.7, 4.4, 4.1, 1.7, r'$P(y>k)=\sigma(s-c_k)$' + '\nk = 1..4', '#fde6c8')
box(2.7, 1.0, 2.3, 1.5, 'EMA teacher\n(no gradient)', '#e8e0f0'); box(5.7, 1.0, 4.1, 1.5, 'distillation on the\nper-threshold probabilities', '#f7d9d9')
arr((2.0, 8.35), (2.7, 8.35)); arr((5.0, 8.35), (5.7, 8.35)); arr((6.55, 7.6), (7.2, 6.15)); arr((3.6, 5.25), (5.7, 5.25)); arr((7.75, 4.4), (7.75, 2.5), c='#a33')
arr((5.0, 1.75), (5.7, 1.75)); arr((4.4, 7.6), (4.4, 2.55), c='#888', ls=':')
ax.text(4.5, 6.6, 'EMA update', rotation=90, fontsize=7, color='#777', ha='left', va='center')
ax.text(5.0, 0.2, 'Student loss: ordinal BCE on P(y>k) + distillation from the teacher.\nTeacher = slow average of the student, with the same cut-points.', ha='center', fontsize=7.5, color='#555')
fig.text(.62, .97, 'B  TOD: cumulative-link head + threshold-level distillation', fontsize=10.5, weight='bold')
fig.text(.5, -.2, 'Panel A: measured scores of the regression model (ViT-B/16, seed 0) on the held-out dataset; each grade is drawn on its own row, scaled to the same peak height. Panel B: schematic of the method.', ha='center', fontsize=8, style='italic', color='#444')
for e in ('png', 'pdf'): fig.savefig(f'{OUT}/fig1_concept_real.{e}')
plt.show(); print('saved', f'{OUT}/fig1_concept_real.png')
