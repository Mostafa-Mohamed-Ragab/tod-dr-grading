# Cell F (paper 2): figures + tables from the saved runs (CPU only, no images, ~1 min). Saves PNG+PDF at 300 dpi to datasets/figures_paper2. Run in a CPU runtime if the GPU one is busy.
import os, json, numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import warnings; warnings.filterwarnings('ignore', category=RuntimeWarning)
import matplotlib
if not os.environ.get('DISPLAY') and 'google.colab' not in str(globals().get('get_ipython', lambda: '')()): matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
BASE, PUBD, OUT = f'{ROOT}/pldg_runs_full', f'{ROOT}/pldg_runs_published', f'{ROOT}/figures_paper2'
SFX = os.environ.get('FIG_SUFFIX', '')
os.makedirs(OUT, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2, 3, 4]
ARMS = ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'GDRNET', 'DGMDR', 'DRGEN']
LAB = {'ERM': 'Softmax (ERM)', 'REG': 'Regression', 'REG_KD': 'Regression + KD', 'ORD': 'Ordinal head only', 'COMBO': 'TOD (ours)', 'GDRNET': 'GDRNet*', 'DGMDR': 'DGM-DR*', 'DRGEN': 'DRGen*'}
COL = {'ERM': '#8c8c8c', 'REG': '#56B4E9', 'REG_KD': '#009E73', 'ORD': '#999933', 'COMBO': '#D55E00', 'GDRNET': '#CC79A7', 'DGMDR': '#0072B2', 'DRGEN': '#E69F00'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'figure.dpi': 110, 'savefig.bbox': 'tight'})

def path(a, tg, sd): return f"{PUBD if a in ('GDRNET', 'DGMDR', 'DRGEN') else BASE}/{a}_{tg}_s{sd}{SFX}.json"
def grid(key):
    M = {}
    for a in ARMS:
        M[a] = np.full((len(TARGETS), len(SEEDS)), np.nan)
        for i, tg in enumerate(TARGETS):
            for j, sd in enumerate(SEEDS):
                p = path(a, tg, sd)
                if os.path.exists(p):
                    v = json.load(open(p)).get(key); M[a][i, j] = np.nan if v is None else v
    return M
Q, OR, AUC, SEN, SEC = grid('qwk'), grid('oracle'), grid('auc_ref'), grid('sens90_ref'), grid('secs')
AV = [a for a in ARMS if np.isfinite(Q[a]).any()]
print('runs found per arm:', {a: int(np.isfinite(Q[a]).sum()) for a in ARMS})

def save(fig, name):
    for e in ('png', 'pdf'): fig.savefig(f'{OUT}/{name}.{e}')
    plt.show(); plt.close(fig); print('saved', name)
def seedmeans(d):                      # d: [targets, seeds] -> per-seed mean over targets (only seeds with all targets)
    ok = np.isfinite(d).all(0); return d[:, ok].mean(0), ok
def ci(x):
    if len(x) < 2: return np.nan
    return stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

# ---- Fig 1: per-target QWK, every seed shown ----
fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=False)
for ax, (i, tg) in zip(axs.ravel(), enumerate(TARGETS)):
    for k, a in enumerate(AV):
        v = Q[a][i][np.isfinite(Q[a][i])]
        ax.scatter(v, np.full(len(v), k) + np.linspace(-.12, .12, len(v)) if len(v) else [], s=12, color=COL[a], alpha=.55, zorder=3)
        if len(v): ax.scatter([v.mean()], [k], s=60, marker='D', color=COL[a], edgecolor='k', linewidth=.7, zorder=4)
    ax.set_yticks(range(len(AV))); ax.set_yticklabels([LAB[a] for a in AV] if ax in axs[:, 0] else []); ax.invert_yaxis()
    ax.set_title(f'Held-out: {tg}', fontsize=9.5); ax.set_xlabel('QWK')
fig.suptitle('Leave-one-domain-out QWK per target (dots: seeds, diamond: mean). *adapted re-implementation', fontsize=10, y=1.0)
fig.tight_layout(); save(fig, 'fig1_per_target_qwk')

# ---- Fig 2: paired seeds (left) and paired differences with 95% CI (right) ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={'width_ratios': [1, 1.15]})
core = [a for a in ('ERM', 'REG', 'REG_KD', 'ORD', 'COMBO') if a in AV]
okc = np.all([np.isfinite(Q[a]).all(0) for a in core], 0)
S = np.array([Q[a][:, okc].mean(0) for a in core])
for j in range(S.shape[1]): a1.plot(range(len(core)), S[:, j], color='#bbbbbb', lw=1, zorder=1)
for k, a in enumerate(core):
    a1.scatter([k] * S.shape[1], S[k], s=22, color=COL[a], zorder=3); a1.scatter([k], [S[k].mean()], s=90, marker='D', color=COL[a], edgecolor='k', zorder=4)
a1.set_xticks(range(len(core))); a1.set_xticklabels([LAB[a].replace(' + ', '\n+ ').replace(' (', '\n(').replace('Ordinal head only', 'Ordinal\nhead only') for a in core], fontsize=7.5); a1.set_ylabel('Mean QWK over 6 held-out domains')
a1.set_title(f'Same seed connected ({int(okc.sum())} seeds)')
rows = []
for a in [x for x in AV if x != 'COMBO']:
    d = Q['COMBO'] - Q[a]; sm, ok = seedmeans(d)
    if ok.sum() >= 2: rows.append((a, sm.mean(), ci(sm), int(ok.sum()), int((sm > 0).sum())))
for k, (a, m, h, n, pos) in enumerate(rows):
    a2.errorbar(m, k, xerr=h, fmt='o', color=COL[a], capsize=3, ms=7)
    a2.text(1.02, k, f'{m:+.4f}  [{m-h:+.4f}, {m+h:+.4f}]  {pos}/{n} seeds', transform=a2.get_yaxis_transform(), va='center', fontsize=7.5)
a2.axvline(0, color='k', lw=.8); a2.set_yticks(range(len(rows))); a2.set_yticklabels([f'vs {LAB[r[0]]}' for r in rows]); a2.invert_yaxis()
a2.set_xlabel('TOD minus method, mean QWK (95% CI over seeds)'); a2.set_title('Paired differences')
fig.tight_layout(); fig.subplots_adjust(wspace=.7); save(fig, 'fig2_paired')

# ---- Fig 3: heatmap of COMBO - method per target ----
others = [a for a in AV if a != 'COMBO']
H = np.full((len(others), len(TARGETS)), np.nan); A = [[''] * len(TARGETS) for _ in others]
for r, a in enumerate(others):
    for c in range(len(TARGETS)):
        d = Q['COMBO'][c] - Q[a][c]; d = d[np.isfinite(d)]
        if len(d): H[r, c] = d.mean(); A[r][c] = f'{d.mean():+.3f}\n{int((d > 0).sum())}/{len(d)}'
fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(others) + 1.6)); vm = np.nanmax(np.abs(H)) if np.isfinite(H).any() else 1
im = ax.imshow(H, cmap='RdBu_r', vmin=-vm, vmax=vm, aspect='auto'); ax.grid(False)
ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels(TARGETS, rotation=20); ax.set_yticks(range(len(others))); ax.set_yticklabels([LAB[a] for a in others])
for r in range(len(others)):
    for c in range(len(TARGETS)): ax.text(c, r, A[r][c], ha='center', va='center', fontsize=7.5)
fig.colorbar(im, ax=ax, label='TOD minus method (QWK)'); ax.set_title('Where TOD helps: mean difference and seeds where TOD is ahead')
save(fig, 'fig3_heatmap')

# ---- Fig 4: TOD vs regression baselines, every (target, seed) pair ----
cmp_ = [a for a in ('REG', 'REG_KD', 'ORD') if a in AV]
fig, axs = plt.subplots(1, len(cmp_), figsize=(4.6 * len(cmp_), 4.3)); axs = np.atleast_1d(axs); tc = plt.cm.tab10(np.arange(6))
for ax, a in zip(axs, cmp_):
    for i, tg in enumerate(TARGETS): ax.scatter(Q[a][i], Q['COMBO'][i], s=26, color=tc[i], label=tg, alpha=.85)
    lo = np.nanmin([Q[a], Q['COMBO']]) - .02; hi = np.nanmax([Q[a], Q['COMBO']]) + .02
    ax.plot([lo, hi], [lo, hi], 'k--', lw=.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    d = (Q['COMBO'] - Q[a]).ravel(); d = d[np.isfinite(d)]
    ax.set_xlabel(f'{LAB[a]} QWK'); ax.set_ylabel('TOD QWK'); ax.set_title(f'TOD above the line in {int((d > 0).sum())}/{len(d)} runs')
axs[0].legend(fontsize=7, frameon=False, loc='upper left'); fig.tight_layout(); save(fig, 'fig4_scatter')

# ---- Fig 5: headroom from threshold placement (oracle - achieved) ----
G = {a: np.nanmean(OR[a] - Q[a], 1) for a in AV}
fig, ax = plt.subplots(figsize=(9.5, 3.8)); w = .8 / len(AV)
for k, a in enumerate(AV): ax.bar(np.arange(len(TARGETS)) + (k - (len(AV) - 1) / 2) * w, G[a], w, color=COL[a], label=LAB[a])
ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels(TARGETS); ax.set_ylabel('Oracle QWK minus achieved QWK')
ax.set_title('Headroom left by the cut-points (oracle uses target labels: ceiling only)'); ax.legend(ncol=4, fontsize=7.5, frameon=False); fig.tight_layout(); save(fig, 'fig5_threshold_headroom')

# ---- Fig 6: referable DR screening metrics. Only seeds where ALL shown arms have all 6 targets (equal n); dots = seeds, diamond = mean ----
def common_seeds(M_, arms):
    ok = np.all([np.isfinite(M_[a]).all(0) for a in arms], 0); return ok
coreA = [a for a in ('ERM', 'REG', 'REG_KD', 'ORD', 'COMBO') if a in AV]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.1)); note = ''
for ax, (M_, nm) in zip(axs, ((AUC, 'AUC, referable DR (grade >= 2)'), (SEN, 'Sensitivity at 90% specificity, referable DR'))):
    av = [a for a in AV if np.isfinite(M_[a]).any()]
    ok = common_seeds(M_, av)
    if not ok.any(): av = [a for a in coreA if np.isfinite(M_[a]).any()]; ok = common_seeds(M_, av)
    note = f'Only seeds where every arm shown has all 6 targets: seeds {[SEEDS[j] for j in np.where(ok)[0]]} (n = {int(ok.sum()) * 6} runs per arm). Arms without runs on these seeds are not shown.'
    for k, a in enumerate(av):
        pm = M_[a][:, ok].mean(0)
        ax.scatter(np.full(len(pm), k) + np.linspace(-.12, .12, len(pm)), pm, s=16, color=COL[a], alpha=.6, zorder=3)
        ax.scatter([k], [pm.mean()], s=80, marker='D', color=COL[a], edgecolor='k', zorder=4)
    ax.set_xticks(range(len(av))); ax.set_xticklabels([LAB[a].replace(' + ', '\n+ ').replace(' (', '\n(').replace('Ordinal head only', 'Ordinal\nhead only') for a in av], fontsize=7); ax.set_title(nm, fontsize=9)
fig.text(.5, -.04, note + ' Differences are small and are not tested.', ha='center', fontsize=7.5, wrap=True)
fig.tight_layout(); save(fig, 'fig6_clinical')

# ---- Fig 7: training cost ----
fig, ax = plt.subplots(figsize=(5.4, 3.2)); sc = [(a, np.nanmean(SEC[a])) for a in AV if np.isfinite(SEC[a]).any()]
ax.bar(range(len(sc)), [v / 60 for _, v in sc], color=[COL[a] for a, _ in sc]); ax.set_xticks(range(len(sc))); ax.set_xticklabels([LAB[a] for a, _ in sc], rotation=25, ha='right')
ax.set_ylabel('Minutes per run (6000 steps)'); ax.set_title('Training cost (varies with GPU type)'); fig.tight_layout(); save(fig, 'fig7_cost')

# ---- Tables: per-target mean +/- sd (CSV and LaTeX) ----
T = pd.DataFrame({LAB[a]: [f'{np.nanmean(Q[a][i]):.3f} ± {np.nanstd(Q[a][i], ddof=1) if np.isfinite(Q[a][i]).sum() > 1 else np.nan:.3f}' for i in range(len(TARGETS))] + [f'{np.nanmean(np.nanmean(Q[a], 1)):.3f}'] for a in AV}, index=TARGETS + ['Mean'])
T.to_csv(f'{OUT}/table_main.csv'); open(f'{OUT}/table_main.tex', 'w').write(T.to_latex(escape=False).replace('±', '$\\pm$'))
print(T.to_string()); print('\nfiles in', OUT, ':', sorted(os.listdir(OUT)))
