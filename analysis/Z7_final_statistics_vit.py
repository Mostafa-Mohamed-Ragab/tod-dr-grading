# Cell Z7: paired statistics with TODFIX (the final method, named TOD in the paper) on ViT-B/16. CPU only, about 1 minute. Reads the saved runs: ERM/REG/REG_KD/ORD/COMBO (= TOD with learned cutpoints) in pldg_runs_full, TODFIX seeds 0-4 in pldg_runs_ctrl (Cell Z4 seeds 0-2, Cell Z5 seeds 3-4), GDRNet/DGM-DR/DRGen in pldg_runs_published (seeds 0-2). Two-sided paired t-test on per-seed mean differences, Holm over 8 comparisons. Seeds 0-2 were used to choose TODFIX, so the numbers on seeds 3-4 are reported separately and no confirmatory claim is made from the five-seed p-values.
import os, json, numpy as np, pandas as pd
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
FULL, CTRL, PUB = f'{ROOT}/pldg_runs_full', f'{ROOT}/pldg_runs_ctrl', f'{ROOT}/pldg_runs_published'
OUTD = f'{ROOT}/figures_paper2'; os.makedirs(OUTD, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2, 3, 4]
FOLD = {'ERM': FULL, 'REG': FULL, 'REG_KD': FULL, 'ORD': FULL, 'COMBO': FULL, 'TODFIX': CTRL, 'GDRNET': PUB, 'DGMDR': PUB, 'DRGEN': PUB}
LAB = {'TODFIX': 'TOD (final, fixed cutpoints)', 'COMBO': 'TOD-learned (learned cutpoints)', 'ERM': 'Softmax', 'REG': 'Regression', 'REG_KD': 'Regression + distillation', 'ORD': 'Ordinal head, no distillation', 'GDRNET': 'GDRNet', 'DGMDR': 'DGM-DR', 'DRGEN': 'DRGen'}
def load(a, tg, sd):
    p = f'{FOLD[a]}/{a}_{tg}_s{sd}.json'
    return json.load(open(p)) if os.path.exists(p) else None
R = {(a, tg, sd): load(a, tg, sd) for a in FOLD for tg in TARGETS for sd in SEEDS}
def seeds_of(a): return [sd for sd in SEEDS if all(R[(a, tg, sd)] is not None for tg in TARGETS)]
HAVE = {a: seeds_of(a) for a in FOLD}
print('complete seeds per arm:', HAVE)
q = lambda a, tg, sd: R[(a, tg, sd)]['qwk']
smean = lambda a, seeds: np.array([np.mean([q(a, tg, sd) for tg in TARGETS]) for sd in seeds])
print('\n=== mean QWK per arm (over its complete seeds) ===')
for a in FOLD:
    if HAVE[a]: print(f'{LAB[a]:34s} seeds {HAVE[a]}  mean {smean(a, HAVE[a]).mean():.4f}')
print('\n=== per-dataset mean QWK (arm: all its complete seeds) ===')
print(pd.DataFrame({LAB[a]: [np.mean([q(a, tg, sd) for sd in HAVE[a]]) for tg in TARGETS] for a in FOLD if HAVE[a]}, index=TARGETS).round(4).to_string())
rows = []
def compare(a, label_seeds=None):
    ss = [sd for sd in HAVE['TODFIX'] if sd in HAVE[a]] if label_seeds is None else [sd for sd in label_seeds if sd in HAVE[a] and sd in HAVE['TODFIX']]
    if len(ss) < 2: return None
    d = smean('TODFIX', ss) - smean(a, ss); n = len(d)
    dt = np.array([[q('TODFIX', tg, sd) - q(a, tg, sd) for tg in TARGETS] for sd in ss])
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n >= 3 else float('nan')
    p = float(stats.ttest_1samp(d, 0).pvalue) if n >= 3 else float('nan')
    return dict(vs=LAB[a], seeds=str(ss), n_seeds=n, diff=float(d.mean()), ci_lo=float(d.mean() - h), ci_hi=float(d.mean() + h), p_raw=p, seeds_positive=int((d > 0).sum()), runs_higher=int((dt > 0).sum()), runs_lower=int((dt < 0).sum()), per_seed=np.round(d, 4).tolist())
print('\n=== TOD (final) minus each arm, all seeds both have (published: seeds 0-2) ===')
COMP = ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'GDRNET', 'DGMDR', 'DRGEN']
res = [compare(a) for a in COMP]; res = [(a, r) for a, r in zip(COMP, res) if r]
ps = np.array([r['p_raw'] for _, r in res]); order = np.argsort(ps); m = len(ps); holm = np.empty(m); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * ps[i])); holm[i] = run
for (a, r), hp in zip(res, holm):
    r['p_holm'] = float(hp); rows.append(r)
    print(f"{r['vs']:34s} diff {r['diff']:+.4f} 95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | p {r['p_raw']:.4f} Holm {r['p_holm']:.4f} | seeds positive {r['seeds_positive']}/{r['n_seeds']} | runs higher/lower {r['runs_higher']}/{r['runs_lower']} | per-seed {r['per_seed']}")
print('\n=== SAME, seeds 3-4 only (not used to choose TOD; descriptive, no p-value) ===')
for a in ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO']:
    r = compare(a, [3, 4])
    if r: print(f"{r['vs']:34s} diff {r['diff']:+.4f} | per-seed {r['per_seed']} | runs higher/lower {r['runs_higher']}/{r['runs_lower']} of {r['runs_higher'] + r['runs_lower']}")
print('\n=== per-dataset: TOD (final) minus regression and minus TOD-learned (mean over seeds 0-4) ===')
for a in ('REG', 'COMBO'):
    print(LAB[a], {tg: round(float(np.mean([q('TODFIX', tg, sd) - q(a, tg, sd) for sd in SEEDS if sd in HAVE[a] and sd in HAVE['TODFIX']])), 4) for tg in TARGETS})
print('\n=== other metrics, mean over datasets and seeds 0-4 (clinical: referable DR AUC and sensitivity at 90% specificity; calibration) ===')
for met in ['auc_ref', 'sens90_ref', 'auc_vt', 'sens90_vt', 'ece_ref', 'brier_ref', 'ece_top', 'nll']:
    out = {}
    for a in ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'TODFIX']:
        v = [R[(a, tg, sd)].get(met) for tg in TARGETS for sd in HAVE[a]]
        out[LAB[a][:12]] = round(float(np.mean(v)), 4) if v and all(x is not None for x in v) else 'n/a'
    print(' ', met, out)
pd.DataFrame(rows).to_csv(f'{OUTD}/stats_todfix_vitb.csv', index=False)
print('\nsaved', f'{OUTD}/stats_todfix_vitb.csv')
print('Caution: TODFIX was chosen after seeing seeds 0-2. Report seeds 3-4 as the check, the five-seed numbers as descriptive, and state that the choice was made after the fact.')
