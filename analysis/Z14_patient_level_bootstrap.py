# Cell: patient-clustered bootstrap of TOD - REG (seed 0), CPU only, no training, a few minutes.
# Clusters = the 'group' column of cache_table.csv. It identifies patients only where the table has repeated groups:
# EyePACS (17,557 groups for 35,049 images) and DeepDRiD (399 groups for 1,561 images). APTOS, DDR and IDRiD have one group per image
# (no patient id available), and Messidor-2 is not in the table, so those stay image-level.
import os, numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
ROOT = '/content/drive/MyDrive/datasets'; SC = f'{ROOT}/pldg_scores'
t = pd.read_csv(f'{ROOT}/cache/cache_table.csv')

def qwk_w(y, p, w, K=5):
    O = np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)
    W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else 0.0

def load(a, tg):
    z = np.load(f'{SC}/{a}_{tg}_s0.npz'); return z['s'].astype(float), z['y'].astype(int), np.asarray(z['c'], float)

rng = np.random.RandomState(0); rows = []
for tg in ['DeepDRiD', 'EyePACS']:
    sub = t[t.dataset == tg]
    s1, y1, c1 = load('REG', tg); s2, y2, c2 = load('TODFIX', tg)
    assert len(sub) == len(y1) == len(y2), f'{tg}: table has {len(sub)} rows, scores {len(y1)}'
    assert (sub.label.values.astype(int) == y1).all() and (y1 == y2).all(), f'{tg}: score order does not match the table order'
    p1, p2 = np.digitize(s1, c1), np.digitize(s2, c2)
    codes = pd.factorize(sub['group'].values)[0]; G = codes.max() + 1; n = len(y1)
    one = np.ones(n); obs = qwk_w(y1, p2, one) - qwk_w(y1, p1, one)
    dc, di = [], []
    for _ in range(1000):
        w = np.bincount(rng.randint(0, G, G), minlength=G)[codes].astype(float)      # patient-level resample
        dc.append(qwk_w(y1, p2, w) - qwk_w(y1, p1, w))
        wi = np.bincount(rng.randint(0, n, n), minlength=n).astype(float)             # image-level resample
        di.append(qwk_w(y1, p2, wi) - qwk_w(y1, p1, wi))
    rows.append(dict(target=tg, images=n, patients=G, diff=obs,
                     patient_lo=np.percentile(dc, 2.5), patient_hi=np.percentile(dc, 97.5),
                     image_lo=np.percentile(di, 2.5), image_hi=np.percentile(di, 97.5)))
df = pd.DataFrame(rows)
print('seed 0, TOD - REG QWK, 1000 resamples (95% percentile intervals):')
print(df.round(4).to_string(index=False))
df.round(4).to_csv(f'{ROOT}/figures_v2/extra_metrics/bootstrap_patient_level.csv', index=False) if os.path.isdir(f'{ROOT}/figures_v2/extra_metrics') else None
