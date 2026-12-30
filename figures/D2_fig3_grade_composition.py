# Cell D2 (revised after review): grade-composition figure with the percentages written in the bars, larger fonts, no title inside the image; table columns renamed to severe-or-worse. Original: dataset statistics table + grade-distribution figure (CPU only, reads the two csv tables, no images, ~10 s). Safe to run in a second tab while the GPU cell runs
import os, numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import warnings; warnings.filterwarnings('ignore')
import matplotlib
if 'google.colab' not in str(globals().get('get_ipython', lambda: '')()): matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets'); OUT = f'{ROOT}/figures_v2'; os.makedirs(OUT, exist_ok=True)
t = pd.read_csv(f'{ROOT}/cache/cache_table.csv'); m = pd.read_csv(f'{ROOT}/cache/messidor2_table.csv')
rows = [(n, g['label'].astype(int).values) for n, g in t.groupby('dataset')] + [('Messidor2', m['label'].astype(int).values)]
order = ['EyePACS', 'DDR', 'APTOS', 'Messidor2', 'DeepDRiD', 'IDRiD']; rows = sorted(rows, key=lambda r: order.index(r[0]) if r[0] in order else 99)
tab = pd.DataFrame({n: np.bincount(l, minlength=5) for n, l in rows}, index=[f'grade {g}' for g in range(5)]).T
tab['total'] = tab.sum(1); pct = tab.iloc[:, :5].div(tab['total'], axis=0) * 100
tab['referable % (>=2)'] = pct.iloc[:, 2:].sum(1); tab['severe-or-worse % (>=3)'] = pct.iloc[:, 3:].sum(1); tab['mean grade'] = [l.mean() for _, l in rows]
print('counts and prevalence:\n', tab.round(2).to_string()); print('\ngrade distribution (%):\n', pct.round(1).to_string())
tab.round(2).to_csv(f'{OUT}/table_datasets.csv'); open(f'{OUT}/table_datasets.tex', 'w').write(tab.round(2).to_latex())
GC = ['#2c7bb6', '#abd9e9', '#e6e6a0', '#fdae61', '#d7191c']
plt.rcParams.update({'font.size': 12}); fig, ax = plt.subplots(figsize=(9.5, 4.6)); left = np.zeros(len(pct))
for g in range(5):
    ax.barh(range(len(pct)), pct.iloc[:, g], left=left, color=GC[g], label=f'grade {g}', edgecolor='w', lw=.5)
    for i_, v_ in enumerate(pct.iloc[:, g].values):
        if v_ >= 3.5: ax.text(left[i_] + v_ / 2, i_, f'{v_:.0f}' if v_ >= 9.5 else f'{v_:.1f}', ha='center', va='center', fontsize=10, color='w' if g in (0, 4) else 'k')
    left += pct.iloc[:, g].values
ax.set_yticks(range(len(pct))); ax.set_yticklabels([f'{n} (n={int(tab.loc[n, "total"]):,})' for n in pct.index]); ax.invert_yaxis(); ax.set_xlabel('% of images'); ax.set_xlim(0, 100)
ax.legend(ncol=5, frameon=False, fontsize=11, loc='upper center', bbox_to_anchor=(.5, -.16)); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for e in ('png', 'pdf'): fig.savefig(f'{OUT}/fig3_grade_composition_v2.{e}', dpi=300, bbox_inches='tight')
plt.show(); print('saved to', OUT)
