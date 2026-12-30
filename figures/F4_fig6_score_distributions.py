# Fig 6 (portrait): score distributions by true grade, one row per held-out dataset, REG (left) and TOD (right). Bigger fonts, no panel letter. Reads the saved scores; no training.
import os, numpy as np
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception: pass
import matplotlib.pyplot as plt
ROOT = '/content/drive/MyDrive/datasets'; OUT = f'{ROOT}/pldg_scores'; FIG = f'{ROOT}/figures'; os.makedirs(FIG, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
ARMS = [('REG', 'Regression'), ('TODFIX', 'TOD')]
GC = ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']
def qwk(y, p, K=5):
    O = np.zeros((K, K)); np.add.at(O, (y, p), 1)
    W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else 0.0
def ocuts(s, y, iters=3, grid=60):
    cuts = np.quantile(s, [.4, .65, .8, .9]).astype(float); lo, hi = s.min() - 1e-6, s.max() + 1e-6
    for _ in range(iters):
        for k in range(4):
            a = cuts[k - 1] if k > 0 else lo; b = cuts[k + 1] if k < 3 else hi; best, bv = cuts[k], -9
            for c in np.linspace(a, b, grid):
                cc = cuts.copy(); cc[k] = c; v = qwk(y, np.digitize(s, cc))
                if v > bv: bv, best = v, c
            cuts[k] = best
    return cuts
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(6, 2, figsize=(7.6, 12.2))
for t, tg in enumerate(TARGETS):
    r, c0 = t, 0
    for k, (a, lab) in enumerate(ARMS):
        ax = axs[r, c0 + k]; z = np.load(f'{OUT}/{a}_{tg}_s0.npz'); s, y, c = z['s'], z['y'].astype(int), z['c']
        bins = np.linspace(np.percentile(s, .5) - .3, np.percentile(s, 99.5) + .3, 45)
        ax.hist([s[y == g] for g in range(5)], bins=bins, stacked=True, color=GC, linewidth=0)
        for x in c: ax.axvline(x, color='k', lw=1.6)
        for x in ocuts(s, y): ax.axvline(x, color='#d62728', lw=1.4, ls='--')
        ax.set_yticks([]); ax.set_title(f"{lab} | {'Messidor-2' if tg == 'Messidor2' else tg}", fontsize=13); ax.set_xlabel('score', fontsize=11); ax.tick_params(labelsize=11)
h = [plt.Rectangle((0, 0), 1, 1, color=GC[g]) for g in range(5)] + [plt.Line2D([0], [0], color='k', lw=1.6), plt.Line2D([0], [0], color='#d62728', lw=1.4, ls='--')]
fig.legend(h, [f'grade {g}' for g in range(5)] + ['cutpoints used', 'target-fitted (oracle) cutpoints'], ncol=4, loc='lower center', frameon=False, fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.6)
p = f'{FIG}/fig6_score_distributions_portrait.png'; fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show(); print('saved', p)
