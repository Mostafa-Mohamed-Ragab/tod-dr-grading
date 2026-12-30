# Cell Fig4+Fig5 with ORD-fixed (CPU only, about 1 minute): Fig 4 = (a) QWK per held-out dataset for seven arms, (b) 2x2 interaction plot (cutpoints x distillation); Fig 5 = paired differences of TOD with ORD-fixed added. Reads the saved runs and writes PNG to figures_v2/ordfix.
import os, json, numpy as np
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
FULL, CTRL, PUB, CS = f'{ROOT}/pldg_runs_full', f'{ROOT}/pldg_runs_ctrl', f'{ROOT}/pldg_runs_published', f'{ROOT}/controls_scores'
OUTD = f'{ROOT}/figures_v2/ordfix'; os.makedirs(OUTD, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2, 3, 4]
FOLD = {'ERM': FULL, 'REG': FULL, 'REG_KD': FULL, 'ORD': FULL, 'COMBO': FULL, 'TODFIX': CTRL, 'ORDFIX': CS, 'GDRNET': PUB, 'DGMDR': PUB, 'DRGEN': PUB}
LAB = {'ERM': 'Softmax', 'REG': 'Regression', 'REG_KD': 'Regression + KD', 'ORD': 'ORD (learned cutpoints)', 'ORDFIX': 'ORD-fixed', 'COMBO': 'TOD-L (learned cutpoints)', 'TODFIX': 'TOD', 'GDRNET': 'GDRNet', 'DGMDR': 'DGM-DR', 'DRGEN': 'DRGen'}
COL = {'ERM': '#8c8c8c', 'REG': '#56B4E9', 'REG_KD': '#009E73', 'ORD': '#E69F00', 'ORDFIX': '#0072B2', 'COMBO': '#CC79A7', 'TODFIX': '#D55E00', 'GDRNET': '#999999', 'DGMDR': '#bbbbbb', 'DRGEN': '#dddddd'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 110})
def load(a, tg, sd):
    p = f'{FOLD[a]}/{a}_{tg}_s{sd}.json'
    return json.load(open(p)) if os.path.exists(p) else None
R = {(a, tg, sd): load(a, tg, sd) for a in FOLD for tg in TARGETS for sd in SEEDS}
HAVE = {a: [sd for sd in SEEDS if all(R[(a, tg, sd)] is not None for tg in TARGETS)] for a in FOLD}
print('complete seeds per arm:', HAVE)
q = lambda a, tg, sd: R[(a, tg, sd)]['qwk']
save = lambda fig, n: (fig.savefig(f'{OUTD}/{n}.png'), fig.savefig(f'{OUTD}/{n}.pdf'), plt.close(fig), print('saved', n))


# ---- Fig 4: (a) QWK per held-out dataset, seven arms (mean over seeds, error bar = SD over seeds); (b) interaction plot ----
main = ['ERM', 'REG', 'REG_KD', 'ORD', 'ORDFIX', 'COMBO', 'TODFIX']
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={'width_ratios': [2.6, 1], 'wspace': .22}); w = 0.84 / len(main)
for k, a in enumerate(main):
    m = [np.mean([q(a, tg, sd) for sd in HAVE[a]]) for tg in TARGETS]; s = [np.std([q(a, tg, sd) for sd in HAVE[a]], ddof=1) for tg in TARGETS]
    ax.bar(np.arange(6) + (k - (len(main) - 1) / 2) * w, m, w, yerr=s, capsize=1.5, color=COL[a], label=LAB[a], error_kw={'lw': .7})
ax.set_xticks(range(6)); ax.set_xticklabels(['Messidor-2' if t == 'Messidor2' else t for t in TARGETS]); ax.set_ylabel('QWK on held-out dataset'); ax.set_ylim(0.35, 1.02)
ax.legend(ncol=4, frameon=False, fontsize=9, loc='upper center'); ax.set_title('(a)', loc='left', fontweight='bold', fontsize=13)
seeds = [sd for sd in SEEDS if all(sd in HAVE[a] for a in ('ORD', 'ORDFIX', 'COMBO', 'TODFIX'))]
sm = lambda a, sd: np.mean([q(a, tg, sd) for tg in TARGETS])
for lab, (a0, a1), c in [('Learned cutpoints', ('ORD', 'COMBO'), '#CC79A7'), ('Fixed cutpoints', ('ORDFIX', 'TODFIX'), '#D55E00')]:
    for sd in seeds: bx.plot([0, 1], [sm(a0, sd), sm(a1, sd)], color=c, alpha=.25, lw=1)
    mm = [np.mean([sm(a, sd) for sd in seeds]) for a in (a0, a1)]; bx.plot([0, 1], mm, 'o-', color=c, lw=2.2, ms=7, label=lab)
    for x, v in zip((0, 1), mm): bx.annotate(f'{v:.3f}', (x, v), textcoords='offset points', xytext=(0, 8 if lab.startswith('Fixed') else -15), ha='center', fontsize=9, color=c)
bx.set_xticks([0, 1]); bx.set_xticklabels(['Without\ndistillation', 'With\ndistillation']); bx.set_xlim(-.3, 1.3); bx.set_ylabel('Mean QWK over six datasets'); bx.legend(frameon=False, fontsize=9, loc='lower right'); bx.set_title('(b)', loc='left', fontweight='bold', fontsize=13)
inter = np.array([(sm('TODFIX', sd) - sm('ORDFIX', sd)) - (sm('COMBO', sd) - sm('ORD', sd)) for sd in seeds]); n = len(inter); h = stats.t.ppf(0.975, n - 1) * inter.std(ddof=1) / np.sqrt(n)
print(f'interaction (distillation effect with fixed minus with learned cutpoints): {inter.mean():+.4f} [{inter.mean() - h:+.4f}, {inter.mean() + h:+.4f}] over seeds {seeds}; per seed {np.round(inter, 4).tolist()}')
save(fig, 'fig4_ordfix')

# ---- Fig 5: paired differences of TOD minus each other arm (mean over datasets; interval over seeds) ----
comp = ['ERM', 'REG', 'REG_KD', 'ORD', 'ORDFIX', 'COMBO', 'GDRNET', 'DGMDR', 'DRGEN']
fig, ax = plt.subplots(figsize=(7.2, 4.0)); ys = []
for i, a in enumerate(comp):
    ss = [sd for sd in HAVE['TODFIX'] if sd in HAVE[a]]
    d = np.array([np.mean([q('TODFIX', tg, sd) - q(a, tg, sd) for tg in TARGETS]) for sd in ss]); n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n >= 3 else np.nan
    y = len(comp) - 1 - i; ys.append(y)
    ax.errorbar(d.mean(), y, xerr=h, fmt='o', color='#D55E00', capsize=3, lw=1.2)
    ax.scatter(d, np.full(n, y), s=12, color='k', alpha=.5, zorder=3)
    print(f'TOD minus {LAB[a]}: {d.mean():+.4f} +- {h:.4f} (seeds {ss})')
ax.axvline(0, color='k', lw=.8); ax.set_yticks(ys); ax.set_yticklabels([LAB[a] + (' (3 seeds)' if a in ('GDRNET', 'DGMDR', 'DRGEN') else '') for a in comp])
ax.set_xlabel('TOD minus comparison arm: mean QWK difference\n(95% t-interval over seeds; dots are seeds)'); save(fig, 'fig5_ordfix')
