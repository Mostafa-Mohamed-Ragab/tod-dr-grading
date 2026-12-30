# Cell Extra (CPU only, reads Drive, no training, ~2-5 min): (1) Table 5 TOD column on seeds 0-2 per dataset (+ published methods), (2) clinical / grade-level metrics for ERM, REG, REG_KD and TOD from the saved seed-0 scores, (3) DDR analysis (REG vs TOD), (4) paired bootstrap of TOD - REG per dataset and leave-one-dataset-out, (5) reliability diagram + Brier for TOD. Everything is printed and saved to ROOT/figures_v2/extra_metrics. Seed-0 results are descriptive.
import os, glob, json, numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import matplotlib
if 'google.colab' not in str(globals().get('get_ipython', lambda: '')()): matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets'); SC = f'{ROOT}/pldg_scores'; OUT = f'{ROOT}/figures_v2/extra_metrics'; os.makedirs(OUT, exist_ok=True)
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']; ARMS = ['ERM', 'REG', 'REG_KD', 'TODFIX']
LAB = {'ERM': 'ERM', 'REG': 'REG', 'REG_KD': 'REG_KD', 'TODFIX': 'TOD'}
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

def qwk(y, p, K=5):
    O = np.zeros((K, K)); np.add.at(O, (y, p), 1); W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (W * E).sum(); return float(1 - (W * O).sum() / den) if den > 0 else 0.0

# ---------- (1) Table 5: TOD (TODFIX) and published methods, seeds 0-2, per dataset ----------
print('=== (1) mean QWK per dataset on seeds 0-2 (all matching JSON files found under', ROOT, ') ===')
found = {}
for f in [p for d in ('pldg_runs_full', 'pldg_runs_ctrl', 'pldg_runs_published') for p in sorted(glob.glob(f'{ROOT}/{d}/*_s[0-2].json'))]:  # ViT-B folders only (Swin-T runs live elsewhere)
    b = os.path.basename(f)[:-5]
    if '_smoke' in b: continue
    try: arm, rest = b.split('_', 1); tg, sd = rest.rsplit('_s', 1)
    except ValueError: continue
    if arm in ('TODFIX', 'GDRNET', 'DGMDR', 'DRGEN', 'REG', 'ERM', 'REG_KD', 'COMBO', 'ORD') and tg in TARGETS:
        try: found.setdefault((arm, tg, int(sd)), (f, json.load(open(f)).get('qwk')))
        except Exception: pass
if found:
    df = pd.DataFrame([{'arm': a, 'target': t, 'seed': s, 'qwk': v[1], 'file': v[0]} for (a, t, s), v in found.items()])
    tab = df.groupby(['arm', 'target'])['qwk'].mean().unstack(0).reindex(TARGETS); tab.loc['Mean'] = tab.mean(); n = df.groupby('arm').size().to_dict()
    print(tab.round(3).to_string()); print('runs per arm (expect 18 = 6 targets x 3 seeds):', n); tab.round(4).to_csv(f'{OUT}/qwk_seeds012_per_dataset.csv')
    print('folders used:', sorted({os.path.dirname(f) for f in df['file']}))
else: print('no JSON runs found under', ROOT)

# ---------- load seed-0 scores ----------
R = {}
for a in ARMS:
    for tg in TARGETS:
        p = f'{SC}/{a}_{tg}_s0.npz'
        if os.path.exists(p): z = np.load(p); R[(a, tg)] = (z['s'].astype(float), z['y'].astype(int), np.asarray(z['c'], float))
print('\nNote: ERM is graded here by rounding its expected grade (the main tables use the better of argmax and rounding, so ERM QWK can differ slightly).')
print('loaded seed-0 score files:', len(R), 'of', len(ARMS) * len(TARGETS))
pred = lambda s, c: np.digitize(s, c)

def auc(s, pos):
    from scipy.stats import rankdata
    n1 = int(pos.sum()); n0 = len(pos) - n1
    return float((rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
def grade_metrics(s, y, c):
    p = pred(s, c); K = 5; rec = []; f1 = []
    for g in range(K):
        tp = ((p == g) & (y == g)).sum(); fn = ((p != g) & (y == g)).sum(); fp = ((p == g) & (y != g)).sum()
        rec.append(tp / (tp + fn) if tp + fn else np.nan); f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)
    ref = y >= 2; sev = y >= 3
    thr = np.quantile(s[~ref], .9)
    return dict(qwk=qwk(y, p), macro_f1=np.nanmean(f1), balanced_acc=np.nanmean(rec), **{f'recall_g{g}': rec[g] for g in range(K)},
                under2=float((p <= y - 2).mean()), over2=float((p >= y + 2).mean()), severe_to_nonref=float((p[sev] < 2).mean()) if sev.any() else np.nan,
                auc_ref=auc(s, ref), sens90_ref=float((s[ref] > thr).mean()), auc_sev=auc(s, sev), mean_bias=float(p.mean() - y.mean()))

# ---------- (2) grade-level and clinical metrics, seed 0 ----------
rows = [dict(arm=LAB[a], target=tg, **grade_metrics(*R[(a, tg)])) for a in ARMS for tg in TARGETS if (a, tg) in R]
M = pd.DataFrame(rows); M.to_csv(f'{OUT}/metrics_seed0_per_dataset.csv', index=False)
print('\n=== (2) seed-0 metrics, mean over the six held-out datasets ===')
cols = ['qwk', 'macro_f1', 'balanced_acc', 'under2', 'over2', 'severe_to_nonref', 'auc_ref', 'sens90_ref', 'auc_sev']
S = M.groupby('arm')[cols].mean().reindex([LAB[a] for a in ARMS]); print(S.round(3).to_string()); S.round(4).to_csv(f'{OUT}/metrics_seed0_mean.csv')
print('\nrecall per true grade (mean over datasets):'); print(M.groupby('arm')[[f'recall_g{g}' for g in range(5)]].mean().reindex([LAB[a] for a in ARMS]).round(3).to_string())
print('\nper-dataset QWK and severe->non-referable rate:'); print(M.pivot_table(index='target', columns='arm', values='severe_to_nonref').round(3).to_string())

# ---------- (3) DDR analysis ----------
print('\n=== (3) DDR: REG vs TOD (seed 0) ===')
for a in ('REG', 'TODFIX'):
    if (a, 'DDR') not in R: continue
    s, y, c = R[(a, 'DDR')]; p = pred(s, c); Cm = np.zeros((5, 5), int); np.add.at(Cm, (y, p), 1)
    print(f'\n{LAB[a]} confusion matrix (rows = true grade, columns = predicted), counts:'); print(pd.DataFrame(Cm, index=[f'true {g}' for g in range(5)], columns=[f'pred {g}' for g in range(5)]).to_string())
    print('mean score per true grade:', [round(float(s[y == g].mean()), 2) for g in range(5)], '| median:', [round(float(np.median(s[y == g])), 2) for g in range(5)])
    print('share of images predicted as each grade:', np.round(np.bincount(p, minlength=5) / len(p), 3).tolist(), '| true share:', np.round(np.bincount(y, minlength=5) / len(y), 3).tolist())
if ('REG', 'DDR') in R and ('TODFIX', 'DDR') in R:
    d = M[(M.target == 'DDR') & M.arm.isin(['REG', 'TOD'])].set_index('arm')[['qwk', 'macro_f1', 'balanced_acc', 'recall_g0', 'recall_g1', 'recall_g2', 'recall_g3', 'recall_g4', 'under2', 'mean_bias']].T
    print('\nDDR metrics:'); print(d.round(3).to_string())

# ---------- (4) paired bootstrap (images) of TOD - REG per dataset, and leave-one-dataset-out ----------
print('\n=== (4) seed 0: TOD - REG QWK, image-level paired bootstrap (1000 resamples) ===')
rng = np.random.RandomState(0); BOOT = {}; res = []
for tg in TARGETS:
    if ('REG', tg) not in R or ('TODFIX', tg) not in R: continue
    s1, y, c1 = R[('REG', tg)]; s2, y2, c2 = R[('TODFIX', tg)]
    if not (len(y) == len(y2) and (y == y2).all()): print('labels differ between arms for', tg, '- skipped'); continue
    p1, p2 = pred(s1, c1), pred(s2, c2); n = len(y); d = []
    for _ in range(1000):
        i = rng.randint(0, n, n); d.append(qwk(y[i], p2[i]) - qwk(y[i], p1[i]))
    BOOT[tg] = np.array(d); res.append(dict(target=tg, diff=qwk(y, p2) - qwk(y, p1), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), n=n))
B = pd.DataFrame(res); print(B.round(4).to_string(index=False)); B.round(4).to_csv(f'{OUT}/bootstrap_tod_minus_reg.csv', index=False)
if len(B) == 6:
    print('\nleave-one-dataset-out: mean TOD - REG over the other five datasets'); print(pd.DataFrame({'left out': B.target, 'mean diff': [B['diff'].drop(i).mean() for i in range(6)]}).round(4).to_string(index=False))
    print('all six:', round(float(B['diff'].mean()), 4))

# ---------- (5) reliability of P(referable) for TOD, Brier, ECE ----------
print('\n=== (5) referable-DR probability P(y >= 2) = sigmoid(s - c2), TOD seed 0 ===')
sig = lambda z: 1 / (1 + np.exp(-z)); fig, axs = plt.subplots(1, 6, figsize=(21, 3.6)); rel = []
for ax, tg in zip(axs, TARGETS):
    if ('TODFIX', tg) not in R: ax.axis('off'); continue
    s, y, c = R[('TODFIX', tg)]; pr = sig(s - c[1]); ref = (y >= 2).astype(float); nb = 15; b = np.minimum((pr * nb).astype(int), nb - 1)
    xs, ys, w = [], [], []; ece = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): xs.append(pr[m].mean()); ys.append(ref[m].mean()); w.append(m.mean()); ece += m.mean() * abs(pr[m].mean() - ref[m].mean())
    ax.plot([0, 1], [0, 1], 'k--', lw=1); ax.plot(xs, ys, 'o-', color='#D55E00'); ax.set_title(f'{tg}\nECE {ece:.3f}, Brier {((pr - ref) ** 2).mean():.3f}', fontsize=11)
    ax.set_xlabel('predicted P(referable)'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    if tg == TARGETS[0]: ax.set_ylabel('observed share')
    rel.append(dict(target=tg, ece_ref=ece, brier_ref=float(((pr - ref) ** 2).mean())))
fig.tight_layout()
for e in ('png', 'pdf'): fig.savefig(f'{OUT}/reliability_tod_referable.{e}', dpi=200, bbox_inches='tight')
print(pd.DataFrame(rel).round(3).to_string(index=False)); pd.DataFrame(rel).round(4).to_csv(f'{OUT}/reliability_tod.csv', index=False)
print('\nsaved to', OUT)
