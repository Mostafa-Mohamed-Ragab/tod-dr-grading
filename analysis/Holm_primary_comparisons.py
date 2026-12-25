# Cell Holm: Holm-adjusted p-values for the seven primary comparisons (TOD minus each of ERM, REG, REG_KD, ORD, GDRNet, DRGen, DGM-DR). CPU only, no training, ~10 s.
# Test: two-sided paired t-test on the per-seed differences (each seed's QWK difference averaged over the 6 held-out datasets). ViT-B/16: seeds 0-4; published methods: seeds 0-2.
import os, json, numpy as np, pandas as pd
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
FULL, PUBD = f'{ROOT}/pldg_runs_full', f'{ROOT}/pldg_runs_published'
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
# (label, arm key in the files, folder, seeds). 'COMBO' is TOD in the file names.
COMP = [('ERM', 'ERM', FULL, range(5)), ('REG', 'REG', FULL, range(5)), ('REG_KD', 'REG_KD', FULL, range(5)), ('ORD', 'ORD', FULL, range(5)),
        ('GDRNet', 'GDRNET', PUBD, range(3)), ('DRGen', 'DRGEN', PUBD, range(3)), ('DGM-DR', 'DGMDR', PUBD, range(3))]
REPORTED = {'ERM': 0.042, 'ORD': 0.020, 'GDRNet': 0.035, 'REG': 0.124, 'REG_KD': 0.209, 'DGM-DR': 0.054, 'DRGen': 0.095}   # values currently written in the paper

def q(folder, arm, tg, sd):
    f = f'{folder}/{arm}_{tg}_s{sd}.json'
    return json.load(open(f))['qwk'] if os.path.exists(f) else np.nan

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

rows = []
for lab, arm, folder, seeds in COMP:
    d = np.array([[q(FULL, 'COMBO', tg, sd) - q(folder, arm, tg, sd) for sd in seeds] for tg in TARGETS])   # 6 targets x seeds
    if not np.isfinite(d).all():
        print(f'{lab}: missing runs ({int(np.isfinite(d).sum())}/{d.size} found), skipped'); continue
    sm = d.mean(0); t, p = stats.ttest_1samp(sm, 0.0)
    ci = stats.t.interval(0.95, len(sm) - 1, loc=sm.mean(), scale=stats.sem(sm))
    rows.append(dict(comparison=f'TOD - {lab}', seeds=len(sm), mean_diff=sm.mean(), CI95=f'[{ci[0]:+.4f}, {ci[1]:+.4f}]', seeds_positive=f'{int((sm > 0).sum())}/{len(sm)}', p_raw=p, label=lab))
if rows:
    df = pd.DataFrame(rows); df['p_holm'] = holm(df['p_raw']); df['reported_in_paper'] = df['label'].map(REPORTED)
    df['matches_paper'] = (df['p_holm'].round(3) - df['reported_in_paper']).abs() < 0.0015
    df = df.drop(columns='label'); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(f'\nHolm over {len(df)} comparisons (two-sided paired t-test on per-seed mean differences)')
    print(df.round(4).to_string(index=False))
    if len(df) < 7: print('\nNOTE: fewer than 7 comparisons found, so the Holm factors differ from the paper. Do not compare with the paper until all 7 are present.')
    elif not df['matches_paper'].all(): print('\nWARNING: some adjusted p-values differ from those in the paper. Send me this table; the paper must be updated to the values printed here.')
    else: print('\nAll adjusted p-values match the paper.')
    os.makedirs(f'{ROOT}/figures_paper2', exist_ok=True); df.to_csv(f'{ROOT}/figures_paper2/holm_primary_comparisons.csv', index=False)
