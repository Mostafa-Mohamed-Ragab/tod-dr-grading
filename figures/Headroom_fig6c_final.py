# Cell Headroom (Fig. 6c): oracle QWK minus achieved QWK on each held-out dataset, for the final method (TOD) and the other arms. CPU only, about 1 minute. Reads saved runs (fields 'oracle' and 'qwk'); mean over each arm's complete seeds (published methods: seeds 0-2).
import os, json, numpy as np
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
FOLD = {'ERM': FULL, 'REG': FULL, 'REG_KD': FULL, 'TODFIX': CTRL, 'GDRNET': PUB, 'DGMDR': PUB, 'DRGEN': PUB}
LAB = {'ERM': 'Softmax (ERM)', 'REG': 'Regression', 'REG_KD': 'Regression + KD', 'TODFIX': 'TOD', 'GDRNET': 'GDRNet*', 'DGMDR': 'DGM-DR*', 'DRGEN': 'DRGen*'}
COL = {'ERM': '#8c8c8c', 'REG': '#56B4E9', 'REG_KD': '#009E73', 'TODFIX': '#D55E00', 'GDRNET': '#CC79A7', 'DGMDR': '#0072B2', 'DRGEN': '#E69F00'}
def load(a, tg, sd):
    p = f'{FOLD[a]}/{a}_{tg}_s{sd}.json'
    return json.load(open(p)) if os.path.exists(p) else None
H = {}
for a in FOLD:
    seeds = [sd for sd in SEEDS if all((lambda r: r is not None and r.get('oracle') is not None)(load(a, tg, sd)) for tg in TARGETS)]
    if not seeds: print('no complete runs with oracle for', a); continue
    H[a] = [float(np.mean([load(a, tg, sd)['oracle'] - load(a, tg, sd)['qwk'] for sd in seeds])) for tg in TARGETS]
    print(f'{LAB[a]:16s} seeds {seeds} | headroom per dataset', np.round(H[a], 3).tolist(), '| mean', round(float(np.mean(H[a])), 4))
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=(9.5, 3.4)); arms = list(H); w = 0.8 / len(arms)
for k, a in enumerate(arms):
    ax.bar(np.arange(6) + (k - (len(arms) - 1) / 2) * w, H[a], w, color=COL[a], label=LAB[a])
ax.set_xticks(range(6)); ax.set_xticklabels(['Messidor-2' if t == 'Messidor2' else t for t in TARGETS]); ax.set_ylabel('Oracle QWK minus achieved QWK')
ax.set_title('Headroom left by the cutpoints (oracle uses target labels: ceiling only)', fontsize=9.5); ax.legend(ncol=4, frameon=False, fontsize=7.5)
fig.savefig(f'{OUTD}/fig5_threshold_headroom_final.png'); fig.savefig(f'{OUTD}/fig5_threshold_headroom_final.pdf'); print('saved fig5_threshold_headroom_final')
