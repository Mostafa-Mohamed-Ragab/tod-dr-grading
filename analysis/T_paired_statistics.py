# Cell T: paired statistics on the saved full-scale runs (no training, ~1 minute)
import os, json, itertools, numpy as np, pandas as pd
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
OUT = os.environ.get('PILOT_OUT', '/content/drive/MyDrive/datasets/pldg_runs_full')
ARMS = ['ERM', 'REG', 'REG_KD', 'COMBO']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2, 3, 4]
rng = np.random.RandomState(0)

# M[arm][t, s] = QWK of that arm on target t, seed s
M = {}
for a in ARMS:
    m = np.full((len(TARGETS), len(SEEDS)), np.nan)
    for i, tg in enumerate(TARGETS):
        for j, sd in enumerate(SEEDS):
            f = f'{OUT}/{a}_{tg}_s{sd}.json'
            if os.path.exists(f): m[i, j] = json.load(open(f))['qwk']
    M[a] = m
    print(f'{a}: {int(np.isfinite(m).sum())}/30 runs found')

def compare(a, b, B=20000):
    d = M[a] - M[b]                       # 6 targets x 5 seeds
    if not np.isfinite(d).all(): return None
    seed_means = d.mean(0)                # one number per seed
    t_ci = stats.t.interval(0.95, len(seed_means) - 1, loc=seed_means.mean(), scale=stats.sem(seed_means))
    # two-way bootstrap: resample targets and seeds together (also covers target-to-target variation)
    bs = np.empty(B)
    for k in range(B):
        ti = rng.randint(0, d.shape[0], d.shape[0]); si = rng.randint(0, d.shape[1], d.shape[1])
        bs[k] = d[np.ix_(ti, si)].mean()
    b_ci = np.percentile(bs, [2.5, 97.5])
    # exact sign-flip test on the 5 per-seed means (conservative, one-sided a > b)
    flips = np.array(list(itertools.product([1, -1], repeat=len(seed_means))))
    p_flip = float(((flips * seed_means).mean(1) >= seed_means.mean() - 1e-12).mean())
    # Wilcoxon on the 30 target x seed pairs (optimistic: pairs of one target are correlated)
    p_w = stats.wilcoxon(d.ravel(), alternative='greater').pvalue
    return dict(pair=f'{a} - {b}', mean=d.mean(), seed_CI=f'[{t_ci[0]:+.4f}, {t_ci[1]:+.4f}]', boot_CI=f'[{b_ci[0]:+.4f}, {b_ci[1]:+.4f}]',
                pairs_positive=f'{int((d > 0).sum())}/30', seeds_positive=f'{int((seed_means > 0).sum())}/5',
                p_signflip_seeds=round(p_flip, 3), p_wilcoxon_30=round(float(p_w), 4))

rows = [r for r in (compare(a, b) for a, b in [('COMBO', 'REG'), ('COMBO', 'REG_KD'), ('REG_KD', 'REG'), ('COMBO', 'ERM'), ('REG', 'ERM'), ('REG_KD', 'ERM')]) if r]
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print('\nPAIRED COMPARISONS (QWK, mean over 6 targets x 5 seeds)')
print(pd.DataFrame(rows).round(4).to_string(index=False))
print('\nseed_CI = t-interval over the 5 per-seed means (what we reported); boot_CI = two-way bootstrap over targets AND seeds (wider, more honest about target variation);')
print('p_signflip_seeds = exact one-sided test on the 5 seed means (smallest possible 0.031); p_wilcoxon_30 = one-sided on 30 pairs (optimistic: pairs from one target are not independent)')

# where does each arm win?
mean_t = pd.DataFrame({a: np.nanmean(M[a], 1) for a in ARMS}, index=TARGETS)
print('\nMEAN QWK PER TARGET\n', mean_t.round(4).to_string())
print('best arm per target:', mean_t.idxmax(1).to_dict())
print('COMBO - REG per target, seeds positive:', {tg: f'{int((M["COMBO"][i] > M["REG"][i]).sum())}/5' for i, tg in enumerate(TARGETS)})

# leave-one-target-out robustness: does the COMBO - REG gain survive dropping any single dataset?
d = M['COMBO'] - M['REG']
if np.isfinite(d).all():
    print('\nCOMBO - REG when one target is dropped:', {tg: round(float(np.delete(d, i, 0).mean()), 4) for i, tg in enumerate(TARGETS)})
    big = [tg for tg in TARGETS if tg in ('EyePACS', 'DDR')]
    print('COMBO - REG on the 4 smaller targets only (exclude EyePACS, DDR):', round(float(d[[i for i, tg in enumerate(TARGETS) if tg not in big]].mean()), 4))
