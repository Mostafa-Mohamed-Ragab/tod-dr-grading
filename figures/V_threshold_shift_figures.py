# Cell V (final method): run seed 0 of TODFIX (the final TOD) and reuse ERM / REG / REG_KD from the earlier run if saved (else re-run them) saving target scores + cut-points, then draw the threshold-shift figures. Resumes from saved runs
import os, gc, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_scores')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0]
LRR, EMA_MAX, LAM_KL, LAM_CDF = 3e-5, 0.995, 0.5, 1.0
STEPS, BS = 6000, 32
try:
    import psutil; RAM_GB = psutil.virtual_memory().total / 2 ** 30
except Exception:
    RAM_GB = 12.0
CAP = None if RAM_GB >= 24 else 10000          # per-domain cap only if RAM is small
if SMOKE: CAP, STEPS, BS, TARGETS, SEEDS = 40, 1, 4, ['DeepDRiD', 'Messidor2'], [0, 1, 2]
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'device: {dev} | smoke: {SMOKE} | RAM {RAM_GB:.0f} GB -> per-domain cap: {CAP} | steps: {STEPS}')

# ---------------- data (preallocated: no double memory) ----------------
def load_all():
    t = pd.read_csv(f'{ROOT}/cache/cache_table.csv')
    n = os.path.getsize(f'{ROOT}/cache/img224.u8') // (224 * 224 * 3)
    assert n > t['idx'].max(), 'img224.u8 smaller than cache_table'
    mm = np.memmap(f'{ROOT}/cache/img224.u8', dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
    rng = np.random.RandomState(0); sel = []
    for name in DOMS[:-1]:
        s = t[t.dataset == name].sort_values('idx')
        if CAP and len(s) > CAP: s = s.iloc[np.sort(rng.choice(len(s), CAP, replace=False))]
        sel.append(s)
    m = pd.read_csv(f'{ROOT}/cache/messidor2_table.csv')
    N = sum(len(s) for s in sel) + len(m)
    X = np.empty((N, 224, 224, 3), np.uint8); Y = np.empty(N, np.int64); D = np.empty(N, np.int64); pos = 0
    for di, s in enumerate(sel):
        idxs = s['idx'].values
        for i in range(0, len(idxs), 512):
            ch = idxs[i:i + 512]; X[pos + i:pos + i + len(ch)] = mm[ch]
        Y[pos:pos + len(s)] = s['label'].values; D[pos:pos + len(s)] = di; pos += len(s)
        print(f'  {DOMS[di]}: {len(s)} images', flush=True)
    mm2 = np.memmap(f'{ROOT}/cache/img384_messidor2.u8', dtype=np.uint8, mode='r', shape=(len(m), 384, 384, 3))
    for i in range(0, len(m), 128):
        x = torch.from_numpy(np.asarray(mm2[i:i + 128])).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=224, mode='bilinear', antialias=True, align_corners=False)
        x = x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy(); X[pos + i:pos + i + len(x)] = x
    Y[pos:pos + len(m)] = m['label'].values; D[pos:pos + len(m)] = 5
    print(f'  Messidor2: {len(m)} images')
    return X, Y, D

TAG = ('full', CAP, SMOKE)
if globals().get('DATA_TAG') != TAG:
    X = Y = D = None; gc.collect()   # drop data left by earlier cells
    print('loading images (one time, may take 10+ min)...'); t0 = time.time()
    X, Y, D = load_all(); DATA_TAG = TAG; print(f'loaded {X.shape} ({X.nbytes / 2 ** 30:.1f} GB) in {time.time()-t0:.0f}s')

# ---------------- metrics ----------------
def qwk(y, p, K=5):
    O = np.zeros((K, K)); np.add.at(O, (y, p), 1)
    W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else 0.0

def fit_cuts(s, y, iters=3, grid=60):  # ceiling only: uses target labels
    cuts = np.quantile(s, [.4, .65, .8, .9]).astype(float); lo, hi = s.min() - 1e-6, s.max() + 1e-6
    for _ in range(iters):
        for k in range(4):
            a = cuts[k - 1] if k > 0 else lo; b = cuts[k + 1] if k < 3 else hi
            best, bv = cuts[k], -9
            for c in np.linspace(a, b, grid):
                cc = cuts.copy(); cc[k] = c
                v = qwk(y, np.digitize(s, cc))
                if v > bv: bv, best = v, c
            cuts[k] = best
    return qwk(y, np.digitize(s, cuts))

# ---------------- model / training ----------------
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
FIXCUTS = np.array([0.5, 1.5, 2.5, 3.5])

def prep(xb, aug):
    x = torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255
    if aug:
        n = x.shape[0]
        for dim in (2, 3):
            m = (torch.rand(n, device=dev) < 0.5).view(-1, 1, 1, 1)
            x = torch.where(m, x.flip(dim), x)
        c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2); b = torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
        x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
    return (x - MEAN) / STD

def build(arm):
    import torchvision
    m = torchvision.models.vit_b_16(weights=None if SMOKE else 'IMAGENET1K_V1')
    m.heads = nn.Linear(768, 5 if arm == 'ERM' else 1)
    nn.init.normal_(m.heads.weight, std=0.01); nn.init.zeros_(m.heads.bias)
    return m.to(dev)

def infer(m, tidx):
    m.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(tidx), 128):
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                outs.append(m(prep(X[tidx[i:i + 128]], False)).float().cpu())
    return torch.cat(outs)

def auc(s, pos):
    from scipy.stats import rankdata
    n1 = int(pos.sum()); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    return float((rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def clinical(s, yt):   # referable DR (grade>=2), vision-threatening (grade>=3); sensitivity at 90% specificity
    out = {}
    for nm, g in (('ref', 2), ('vt', 3)):
        pos = yt >= g; out[f'auc_{nm}'] = auc(s, pos)
        if pos.sum() and (~pos).sum():
            thr = np.quantile(s[~pos], 0.90); out[f'sens90_{nm}'] = float((s[pos] > thr).mean())
        else: out[f'sens90_{nm}'] = float('nan')
    return out

def erm_metrics(o, yt):
    p = F.softmax(o, 1).numpy(); e = p @ np.arange(5)
    a = qwk(yt, p.argmax(1)); r_ = qwk(yt, np.digitize(e, [.5, 1.5, 2.5, 3.5]))
    return dict(qwk_argmax=a, qwk_round=r_, qwk=max(a, r_), oracle=fit_cuts(e, yt), **clinical(e, yt))

def score_metrics(o, c, yt):
    s = o.squeeze(1).numpy()
    return dict(qwk=qwk(yt, (s[:, None] > c[None]).sum(1)), oracle=fit_cuts(s, yt), **clinical(s, yt))

def run(arm, target, SEED):
    import copy
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
    model = build(arm); teacher = None
    if arm in ('COMBO', 'TODFIX', 'REG_KD'):
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters(): p.requires_grad_(False)
        sp = list(model.parameters()); tp = list(teacher.parameters())
    bb = [p for n, p in model.named_parameters() if not n.startswith('heads')]
    groups = [{'params': bb, 'lr': LRR, 'weight_decay': 0.05}, {'params': list(model.heads.parameters()), 'lr': LRR * 10, 'weight_decay': 0.0}]
    cut0 = nn.Parameter(torch.tensor(-1.5, device=dev)); craw = nn.Parameter(torch.full((3,), 0.5413, device=dev))
    if arm == 'COMBO': groups.append({'params': [cut0, craw], 'lr': 1e-2, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    cuts = lambda: cut0 + torch.cat([torch.zeros(1, device=dev), torch.cumsum(F.softplus(craw), 0)])
    ks = torch.arange(4, device=dev); fixc = torch.tensor(FIXCUTS, device=dev, dtype=torch.float32)
    t0 = time.time(); model.train()
    for step in range(STEPS):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, STEPS - warm)))
        for g, l in zip(opt.param_groups, base_lrs): g['lr'] = l * f
        dl = rng.randint(0, ns, BS); idx = np.array([pools[j][rng.randint(len(pools[j]))] for j in dl]); idx = np.sort(idx)
        x = prep(X[idx], True); y = torch.from_numpy(Y[idx]).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            out = model(x)
        out = out.float()
        if arm == 'ERM':
            loss = F.cross_entropy(out, y)
        elif arm == 'REG':
            loss = F.smooth_l1_loss(out.squeeze(1), y.float())
        else:   # COMBO: cumulative-link + EMA-teacher distillation | REG_KD: regression + same distillation, fixed cuts
            c = cuts() if arm == 'COMBO' else fixc; zs = out.squeeze(1)[:, None] - c[None]
            if arm in ('COMBO', 'TODFIX'): loss = F.binary_cross_entropy_with_logits(zs, (y[:, None] > ks[None]).float())
            else: loss = F.smooth_l1_loss(out.squeeze(1), y.float())
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                tout = teacher(prep(X[idx], False))
            pt = torch.sigmoid(tout.float().squeeze(1)[:, None] - c.detach()[None]); ps = torch.sigmoid(zs)
            bce = F.binary_cross_entropy_with_logits(zs, pt); cdf = ((ps - pt) ** 2).sum(1).mean()
            lam = min(1.0, (step + 1) / (0.2 * STEPS))
            loss = loss + lam * (LAM_KL * bce + LAM_CDF * cdf)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        if teacher is not None:
            d = min(EMA_MAX, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_mul_(tp, d); torch._foreach_add_(tp, [p.detach() for p in sp], alpha=1 - d)
        if step == 19 or (step + 1) % 1000 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx)), 'steps': STEPS}
    o = infer(model, tidx)
    if arm == 'ERM':
        r.update(erm_metrics(o, yt)); s_ = (F.softmax(o, 1).numpy() @ np.arange(5)); c_ = FIXCUTS.copy()
    elif arm in ('REG', 'REG_KD', 'TODFIX'):
        r.update(score_metrics(o, FIXCUTS, yt)); s_ = o.squeeze(1).numpy(); c_ = FIXCUTS.copy()
    else:
        c_ = cuts().detach().cpu().numpy(); r.update(score_metrics(o, c_, yt)); s_ = o.squeeze(1).numpy()
    r['_s'] = s_.astype(np.float32); r['_c'] = np.asarray(c_, dtype=np.float64); r['_y'] = yt.astype(np.int8)
    r['secs'] = round(time.time() - t0)
    del model, opt, teacher; torch.cuda.empty_cache()
    return r

sfx = '_smoke' if SMOKE else ''
fname = lambda a, tg, sd: f'{OUT}/{a}_{tg}_s{sd}{sfx}'
def save_run(r, a, tg, sd):
    np.savez_compressed(fname(a, tg, sd) + '.npz', s=r.pop('_s'), c=r.pop('_c'), y=r.pop('_y')); json.dump(r, open(fname(a, tg, sd) + '.json', 'w'))
ORDER = ['TODFIX', 'REG', 'ERM', 'REG_KD']   # TODFIX = the final TOD (fixed cutpoints); the other three are reused from the earlier run if saved
for arm in ORDER:
    for tg in TARGETS:
        sd = SEEDS[0]
        if os.path.exists(fname(arm, tg, sd) + '.npz'): continue
        print(f'=== {arm} | target {tg} | seed {sd} ===', flush=True); r = run(arm, tg, sd); save_run(r, arm, tg, sd)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

# ---------------- figures (read the saved scores; skip anything missing) ----------------
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 110})
FIG = f'{ROOT}/figures' if not SMOKE else f'{OUT}/figs'; os.makedirs(FIG, exist_ok=True)
COL = {'ERM': '#8c8c8c', 'REG': '#56B4E9', 'REG_KD': '#009E73', 'TODFIX': '#D55E00'}
LAB = {'ERM': 'Softmax (ERM)', 'REG': 'Regression', 'REG_KD': 'Regression + KD', 'TODFIX': 'TOD'}
GRADE_COL = ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']
def getrun(a, tg):
    p = fname(a, tg, SEEDS[0]) + '.npz'
    if not os.path.exists(p): return None
    z = np.load(p); return z['s'], z['y'].astype(int), z['c']
def ocuts(s, y, iters=3, grid=60):    # same search as fit_cuts, but returns the cut-points (ceiling only: uses target labels)
    cuts = np.quantile(s, [.4, .65, .8, .9]).astype(float); lo, hi = s.min() - 1e-6, s.max() + 1e-6
    for _ in range(iters):
        for k in range(4):
            a_ = cuts[k - 1] if k > 0 else lo; b_ = cuts[k + 1] if k < 3 else hi; best, bv = cuts[k], -9
            for c in np.linspace(a_, b_, grid):
                cc = cuts.copy(); cc[k] = c; v = qwk(y, np.digitize(s, cc))
                if v > bv: bv, best = v, c
            cuts[k] = best
    return cuts
pred = lambda s, c: np.digitize(s, c)
nT = len(TARGETS); R = {(a, tg): getrun(a, tg) for a in COL for tg in TARGETS}; OC = {k: ocuts(v[0], v[1]) for k, v in R.items() if v is not None}
def save(fig, name):
    for e in ('png', 'pdf'): fig.savefig(f'{FIG}/{name}.{e}')
    plt.show(); plt.close(fig); print('saved', name)

# ---- V1: score distributions with the cut-points each method actually uses (solid) and the oracle cut-points (dashed) ----
rows_ = [a for a in ('REG', 'TODFIX') if any(R[(a, tg)] is not None for tg in TARGETS)]
if rows_:
    fig, axs = plt.subplots(len(rows_), nT, figsize=(2.6 * nT, 2.5 * len(rows_)), squeeze=False)
    for i, a in enumerate(rows_):
        for j, tg in enumerate(TARGETS):
            ax = axs[i, j]; v = R[(a, tg)]
            if v is None: ax.axis('off'); continue
            s, y, c = v; bins = np.linspace(np.percentile(s, .5) - .3, np.percentile(s, 99.5) + .3, 45)
            ax.hist([s[y == g] for g in range(5)], bins=bins, stacked=True, color=GRADE_COL, density=False, linewidth=0)
            for x_ in c: ax.axvline(x_, color='k', lw=1.3)
            for x_ in OC[(a, tg)]: ax.axvline(x_, color='#d62728', lw=1.1, ls='--')
            ax.set_yticks([]); ax.set_title(f'{LAB[a]} | {tg}' if i == 0 else LAB[a], fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=GRADE_COL[g]) for g in range(5)] + [plt.Line2D([0], [0], color='k', lw=1.3), plt.Line2D([0], [0], color='#d62728', lw=1.1, ls='--')]
    fig.legend(h, [f'grade {g}' for g in range(5)] + ['cut-points used', 'oracle cut-points (uses target labels)'], ncol=7, loc='lower center', frameon=False, fontsize=8, bbox_to_anchor=(.5, -.04))
    fig.suptitle('Held-out score distributions and where the cut-points fall', y=1.01); fig.tight_layout(); save(fig, 'figV1_score_distributions')

# ---- V2: how far each method's cut-points are from the oracle cut-points (mean absolute distance, grade units) ----
dist = {a: [np.abs(R[(a, tg)][2] - OC[(a, tg)]).mean() if R[(a, tg)] is not None else np.nan for tg in TARGETS] for a in COL}
fig, ax = plt.subplots(figsize=(8.2, 3.4)); av = [a for a in COL if np.isfinite(dist[a]).any()]; w = .8 / max(1, len(av))
for k, a in enumerate(av): ax.bar(np.arange(nT) + (k - (len(av) - 1) / 2) * w, dist[a], w, color=COL[a], label=LAB[a])
ax.set_xticks(range(nT)); ax.set_xticklabels(TARGETS); ax.set_ylabel('Mean |cut-point - oracle cut-point|'); ax.legend(frameon=False, ncol=4, fontsize=7.5)
ax.set_title('Distance of the cut-points from the best achievable cut-points (lower is better)'); fig.tight_layout(); save(fig, 'figV2_cut_distance')

# ---- V3: signed bias of the predicted grade (mean predicted - mean true) per target ----
bias = {a: [ (pred(R[(a, tg)][0], R[(a, tg)][2]).mean() - R[(a, tg)][1].mean()) if R[(a, tg)] is not None else np.nan for tg in TARGETS] for a in COL}
fig, ax = plt.subplots(figsize=(8.2, 3.4))
for k, a in enumerate(av): ax.bar(np.arange(nT) + (k - (len(av) - 1) / 2) * w, bias[a], w, color=COL[a], label=LAB[a])
ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(nT)); ax.set_xticklabels(TARGETS); ax.set_ylabel('Mean predicted grade - mean true grade'); ax.legend(frameon=False, ncol=4, fontsize=7.5)
ax.set_title('Systematic over- or under-grading on each held-out domain'); fig.tight_layout(); save(fig, 'figV3_grade_bias')

# ---- V4: row-normalised confusion matrices, REG vs TOD (TODFIX in code), per target ----
if rows_:
    fig, axs = plt.subplots(len(rows_), nT, figsize=(2.3 * nT, 2.4 * len(rows_)), squeeze=False)
    for i, a in enumerate(rows_):
        for j, tg in enumerate(TARGETS):
            ax = axs[i, j]; v = R[(a, tg)]
            if v is None: ax.axis('off'); continue
            s, y, c = v; p = pred(s, c); Cm = np.zeros((5, 5)); np.add.at(Cm, (y, p), 1); Cm = Cm / np.maximum(Cm.sum(1, keepdims=True), 1)
            ax.imshow(Cm, cmap='Blues', vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(5)); ax.set_yticks(range(5))
            ax.set_title(f'{LAB[a]} | {tg}' if i == 0 else LAB[a], fontsize=8); ax.set_xlabel('predicted'); ax.set_ylabel('true') if j == 0 else None
            for r_ in range(5):
                for c_ in range(5):
                    if Cm[r_, c_] >= .05: ax.text(c_, r_, f'{Cm[r_, c_]:.2f}'[1:] if Cm[r_, c_] < 1 else '1', ha='center', va='center', fontsize=6, color='w' if Cm[r_, c_] > .5 else 'k')
    fig.suptitle('Confusion matrices (rows sum to 1)', y=1.01); fig.tight_layout(); save(fig, 'figV4_confusion')

# ---- V5: mean absolute grade error by true grade (average over targets, each target weighted equally) ----
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for a in av:
    E = []
    for tg in TARGETS:
        v = R[(a, tg)]
        if v is None: continue
        s, y, c = v; p = pred(s, c); E.append([np.abs(p[y == g] - g).mean() if (y == g).any() else np.nan for g in range(5)])
    if E: ax.plot(range(5), np.nanmean(E, 0), marker='o', color=COL[a], label=f'{LAB[a]} ({len(E)} targets)')
ax.set_xticks(range(5)); ax.set_xlabel('True grade'); ax.set_ylabel('Mean |predicted - true grade|'); ax.legend(frameon=False, fontsize=7.5); ax.set_title('Error by severity (seed 0)'); fig.tight_layout(); save(fig, 'figV5_error_by_grade')

# ---- table: seed-0 numbers of this re-run (for the text next to the figures) ----
rows = [{'arm': a, 'target': tg, **{k: json.load(open(fname(a, tg, SEEDS[0]) + '.json')).get(k) for k in ('qwk', 'oracle')}} for a in COL for tg in TARGETS if os.path.exists(fname(a, tg, SEEDS[0]) + '.json')]
if rows:
    Tb = pd.DataFrame(rows).pivot(index='target', columns='arm', values='qwk'); Tb.loc['MEAN'] = Tb.mean(); print('\nseed-0 QWK of this re-run:\n', Tb.round(4).to_string()); Tb.to_csv(f'{FIG}/seed0_rerun_qwk.csv')
print('figures in', FIG)
