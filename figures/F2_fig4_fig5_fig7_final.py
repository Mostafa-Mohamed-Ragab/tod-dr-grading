# Cell F2: figures 4, 5 and 7 of the paper for the final method (TOD = fixed cutpoints; TOD-L = learned cutpoints). CPU only, about 1 minute. Reads the saved runs from pldg_runs_full / pldg_runs_ctrl / pldg_runs_published and writes PNG and PDF to figures_paper2.
import os, json, numpy as np
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
FULL, CTRL, PUB = f'{ROOT}/pldg_runs_full', f'{ROOT}/pldg_runs_ctrl', f'{ROOT}/pldg_runs_published'
OUTD = f'{ROOT}/figures_paper2'; os.makedirs(OUTD, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2, 3, 4]
FOLD = {'ERM': FULL, 'REG': FULL, 'REG_KD': FULL, 'ORD': FULL, 'COMBO': FULL, 'TODFIX': CTRL, 'GDRNET': PUB, 'DGMDR': PUB, 'DRGEN': PUB}
LAB = {'ERM': 'Softmax', 'REG': 'Regression', 'REG_KD': 'Regression + KD', 'ORD': 'Ordinal head', 'COMBO': 'TOD-L (learned cutpoints)', 'TODFIX': 'TOD', 'GDRNET': 'GDRNet', 'DGMDR': 'DGM-DR', 'DRGEN': 'DRGen'}
COL = {'ERM': '#8c8c8c', 'REG': '#56B4E9', 'REG_KD': '#009E73', 'ORD': '#E69F00', 'COMBO': '#CC79A7', 'TODFIX': '#D55E00', 'GDRNET': '#999999', 'DGMDR': '#bbbbbb', 'DRGEN': '#dddddd'}
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 110})
def load(a, tg, sd):
    p = f'{FOLD[a]}/{a}_{tg}_s{sd}.json'
    return json.load(open(p)) if os.path.exists(p) else None
R = {(a, tg, sd): load(a, tg, sd) for a in FOLD for tg in TARGETS for sd in SEEDS}
HAVE = {a: [sd for sd in SEEDS if all(R[(a, tg, sd)] is not None for tg in TARGETS)] for a in FOLD}
print('complete seeds per arm:', HAVE)
q = lambda a, tg, sd: R[(a, tg, sd)]['qwk']
save = lambda fig, n: (fig.savefig(f'{OUTD}/{n}.png'), fig.savefig(f'{OUTD}/{n}.pdf'), plt.close(fig), print('saved', n))

# ---- Fig 4: QWK per held-out dataset, main arms (mean over seeds, error bar = SD over seeds) ----
main = ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'TODFIX']
fig, ax = plt.subplots(figsize=(9, 3.4)); w = 0.8 / len(main)
for k, a in enumerate(main):
    m = [np.mean([q(a, tg, sd) for sd in HAVE[a]]) for tg in TARGETS]; s = [np.std([q(a, tg, sd) for sd in HAVE[a]], ddof=1) for tg in TARGETS]
    ax.bar(np.arange(6) + (k - (len(main) - 1) / 2) * w, m, w, yerr=s, capsize=1.5, color=COL[a], label=LAB[a], error_kw={'lw': .7})
ax.set_xticks(range(6)); ax.set_xticklabels(['Messidor-2' if t == 'Messidor2' else t for t in TARGETS]); ax.set_ylabel('QWK on held-out dataset'); ax.set_ylim(0.35, 1.0)
ax.legend(ncol=3, frameon=False, fontsize=7.5, loc='upper center'); save(fig, 'fig4_per_target_qwk')

# ---- Fig 5: paired differences of TOD minus each other arm (mean over datasets; interval over seeds) ----
comp = ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'GDRNET', 'DGMDR', 'DRGEN']
fig, ax = plt.subplots(figsize=(6.2, 3.4)); ys = []
for i, a in enumerate(comp):
    ss = [sd for sd in HAVE['TODFIX'] if sd in HAVE[a]]
    d = np.array([np.mean([q('TODFIX', tg, sd) - q(a, tg, sd) for tg in TARGETS]) for sd in ss]); n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n >= 3 else np.nan
    y = len(comp) - 1 - i; ys.append(y)
    ax.errorbar(d.mean(), y, xerr=h, fmt='o', color='#D55E00', capsize=3, lw=1.2)
    ax.scatter(d, np.full(n, y), s=10, color='k', alpha=.5, zorder=3)
    print(f'TOD minus {LAB[a]}: {d.mean():+.4f} +- {h:.4f} (seeds {ss})')
ax.axvline(0, color='k', lw=.8); ax.set_yticks(ys); ax.set_yticklabels([LAB[a] + (' (3 seeds)' if a in ('GDRNET', 'DGMDR', 'DRGEN') else '') for a in comp])
ax.set_xlabel('TOD minus comparison arm: mean QWK difference\n(95% t-interval over seeds; dots are seeds)'); save(fig, 'fig5_paired_differences')

# ---- Fig 7: screening metrics for referable DR, arms for which every run has them ----
mets = [('auc_ref', 'AUC, referable DR'), ('sens90_ref', 'Sensitivity at 90% specificity, referable DR')]
arms7 = [a for a in main if HAVE[a] and all(R[(a, tg, sd)].get('auc_ref') is not None for tg in TARGETS for sd in HAVE[a])]
print('arms with screening metrics for all their runs:', {a: HAVE[a] for a in arms7})
if arms7:
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4), gridspec_kw={'wspace': .38})
    for ax, (mk, ml) in zip(axs, mets):
        for k, a in enumerate(arms7):
            v = [np.mean([R[(a, tg, sd)][mk] for tg in TARGETS]) for sd in HAVE[a]]
            ax.scatter(np.full(len(v), k) + np.linspace(-.12, .12, len(v)), v, s=12, color=COL[a], alpha=.7); ax.scatter([k], [np.mean(v)], marker='D', s=40, color=COL[a], edgecolor='k', zorder=3)
        ax.set_xticks(range(len(arms7))); ax.set_xticklabels([f'{LAB[a]}\n({len(HAVE[a])} seeds)' for a in arms7], fontsize=7, rotation=20, ha='right'); ax.set_ylabel(ml.replace(', referable DR','\n(referable DR)'), fontsize=8)
    save(fig, 'fig7_screening_metrics')
