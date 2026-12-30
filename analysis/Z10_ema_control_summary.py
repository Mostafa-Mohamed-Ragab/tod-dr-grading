# Cell X2 summary: reads the saved X2 JSONs and prints REG_EMA and TODFIX (student vs EMA copy). No training.
import os, json, glob
import numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
OUT = '/content/drive/MyDrive/datasets/controls_scores'
rows = []
for f in sorted(glob.glob(f'{OUT}/*.json')):
    b = os.path.basename(f)
    if '_smoke' in b: continue
    arm = 'REG_EMA' if b.startswith('REG_EMA_') else 'TODFIX' if b.startswith('TODFIX_') else None
    if arm is None: continue
    r = json.load(open(f)); r['arm'] = arm; rows.append(r)
df = pd.DataFrame(rows)
assert len(df), 'no X2 files found in ' + OUT
print('runs per arm:', df.groupby('arm').size().to_dict())
print('\nmean QWK (student = as in the paper, EMA copy = averaged weights):')
print(df.groupby('arm')[['qwk', 'qwk_ema_model']].mean().round(4).to_string())
print('\nper target, student:')
print(df.pivot_table(index='target', columns='arm', values='qwk').round(3).to_string())
print('\nper target, EMA copy:')
print(df.pivot_table(index='target', columns='arm', values='qwk_ema_model').round(3).to_string())
ps = df.groupby(['arm', 'seed'])[['qwk', 'qwk_ema_model']].mean().round(4)
print('\nper seed means:'); print(ps.to_string())
if set(df.arm) == {'REG_EMA', 'TODFIX'}:
    m = df.pivot_table(index=['target', 'seed'], columns='arm', values=['qwk', 'qwk_ema_model'])
    for k, name in [('qwk', 'student'), ('qwk_ema_model', 'EMA copy')]:
        d = m[(k, 'TODFIX')] - m[(k, 'REG_EMA')]
        sm = d.groupby('seed').mean()
        print(f'\nTOD - REG ({name}): mean {d.mean():+.4f} | per-seed {sm.round(4).tolist()} | seeds > 0: {(sm > 0).sum()}/{len(sm)}')
