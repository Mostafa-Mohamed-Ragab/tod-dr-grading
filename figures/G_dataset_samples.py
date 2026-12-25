# Cell G (paper 2): one random image per dataset and DR grade (fixed seed, not cherry-picked). CPU only, ~1 min. Saves PNG+PDF to datasets/figures_paper2.
import os, numpy as np, pandas as pd
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass
import matplotlib
if 'google.colab' not in str(globals().get('get_ipython', lambda: '')()): matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets'); OUT = f'{ROOT}/figures_paper2'; os.makedirs(OUT, exist_ok=True)
SEED = 0
ROWS = ['EyePACS', 'DDR', 'APTOS', 'DeepDRiD', 'IDRiD', 'Messidor2']
GR = ['0 No DR', '1 Mild', '2 Moderate', '3 Severe', '4 Proliferative']
t = pd.read_csv(f'{ROOT}/cache/cache_table.csv')
n = os.path.getsize(f'{ROOT}/cache/img224.u8') // (224 * 224 * 3)
mm = np.memmap(f'{ROOT}/cache/img224.u8', dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
m = pd.read_csv(f'{ROOT}/cache/messidor2_table.csv')
mm2 = np.memmap(f'{ROOT}/cache/img384_messidor2.u8', dtype=np.uint8, mode='r', shape=(len(m), 384, 384, 3))
rng = np.random.RandomState(SEED)
def pick(name, g):
    if name == 'Messidor2':
        ii = np.where(m['label'].values == g)[0]
        if not len(ii): return None
        from PIL import Image
        return np.asarray(Image.fromarray(np.asarray(mm2[rng.choice(ii)])).resize((224, 224), Image.LANCZOS))
    s = t[(t.dataset == name) & (t.label == g)]
    return None if not len(s) else np.asarray(mm[int(s['idx'].values[rng.randint(len(s))])])
fig, axs = plt.subplots(len(ROWS), 5, figsize=(7.6, 9.0))
for r, name in enumerate(ROWS):
    for g in range(5):
        ax = axs[r, g]; im = pick(name, g); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if im is not None: ax.imshow(im)
        else: ax.text(.5, .5, 'none', ha='center', va='center', transform=ax.transAxes, color='#888'); ax.set_facecolor('#f4f4f4')
        if r == 0: ax.set_title(GR[g], fontsize=8.5)
        if g == 0: ax.set_ylabel(name.replace('Messidor2', 'Messidor-2'), fontsize=9, rotation=90, labelpad=6)
fig.suptitle('One randomly drawn image per dataset and grade (fixed seed, 224 x 224 after preprocessing)', fontsize=9, y=0.995)
fig.tight_layout(pad=0.4)
for e in ('png', 'pdf'): fig.savefig(f'{OUT}/fig_dataset_samples.{e}', dpi=300, bbox_inches='tight')
plt.show(); print('saved', f'{OUT}/fig_dataset_samples.png')
