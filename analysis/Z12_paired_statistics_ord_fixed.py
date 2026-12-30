# Cell Paired stats (CPU only, reads Drive, no training, ~1 min): per-seed mean QWK and paired differences (95% t-intervals over seeds) for ORD-fixed against the other ViT-B/16 arms.
import os, glob, json, numpy as np, pandas as pd
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
ARMS = ['ERM', 'REG', 'REG_KD', 'ORD', 'COMBO', 'ORDFIX', 'TODFIX']
found = {}
for d in ('pldg_runs_full', 'pldg_runs_ctrl', 'pldg_runs_published', 'controls_scores'):
    for f in sorted(glob.glob(f'{ROOT}/{d}/*_s[0-4].json')):
        b = os.path.basename(f)[:-5]
        if '_smoke' in b: continue
        arm = next((a for a in sorted(ARMS, key=len, reverse=True) if b.startswith(a + '_')), None)
        if arm is None: continue
        try: tg, sd = b[len(arm) + 1:].rsplit('_s', 1)
        except ValueError: continue
        if arm in ARMS and tg in TARGETS:
            try: found.setdefault((arm, tg, int(sd)), json.load(open(f))['qwk'])
            except Exception: pass
assert found, f'no JSON files found under {ROOT} (is Drive mounted?)'
df = pd.DataFrame([{'arm': a, 'target': t, 'seed': s, 'qwk': v} for (a, t, s), v in found.items()])
print('runs per arm (expect 30):', df.groupby('arm').size().to_dict())
ps = df.groupby(['arm', 'seed'])['qwk'].mean().unstack(0)[[a for a in ARMS if a in df.arm.unique()]]
print('\nper-seed mean QWK (mean over six targets):'); print(ps.round(4).to_string()); print('mean:', ps.mean().round(4).to_dict())
pt = df.groupby(['arm', 'target'])['qwk'].mean().unstack(0).reindex(TARGETS); pt.loc['Mean'] = pt.mean()
print('\nmean QWK per dataset (all seeds):'); print(pt.round(3).to_string())
pair = df.set_index(['target', 'seed', 'arm'])['qwk'].unstack('arm')
def cmp(a, b):
    if a not in ps or b not in ps: return
    d = (ps[a] - ps[b]).dropna(); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    q = (pair[a] - pair[b]).dropna()
    print(f'{a:7s} minus {b:7s}: {m:+.4f} [{m - t * se:+.4f}, {m + t * se:+.4f}]  seeds>0: {(d > 0).sum()}/{n}  target-seed pairs>0: {(q > 0).sum()}/{len(q)}  p={stats.ttest_1samp(d, 0).pvalue:.4f}')
print('\npaired differences (over seeds, 95% t-interval):')
for a, b in [('ORDFIX', 'ORD'), ('ORDFIX', 'REG'), ('ORDFIX', 'REG_KD'), ('ORDFIX', 'ERM'), ('ORDFIX', 'COMBO'), ('TODFIX', 'ORDFIX'), ('TODFIX', 'ORD'), ('TODFIX', 'REG')]: cmp(a, b)
print('\nper dataset, TODFIX minus ORDFIX and ORDFIX minus REG (mean over seeds):')
print(pd.DataFrame({'TOD-ORDFIX': pt['TODFIX'] - pt['ORDFIX'], 'ORDFIX-REG': pt['ORDFIX'] - pt['REG']}).round(3).to_string())
