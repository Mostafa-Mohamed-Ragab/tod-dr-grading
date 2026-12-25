# Cell P: baselines. 6 targets x 3 seeds: SPSD-ViT (re-implementation) / ERM+EMA / REGRESSION / GroupDRO. Compared with the saved ERM / ORD / COMBO runs
import os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_runs_L')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']   # DeepDRiD, IDRiD = fresh targets (never used in any decision)
SEEDS = [0, 1, 2]
ARMS = ['SPSD', 'ERM_EMA', 'REG', 'GDRO']; OLD = ['ERM', 'ORD', 'COMBO']
ARM_LR = {a: 3e-5 for a in ARMS}
EMA_MAX = 0.995
BETA_T, LAM_SPSD, GDRO_ETA = 0.8, 0.7, 0.01   # SPSD paper defaults (beta_T=0.8, lambda=0.7); GroupDRO eta=0.01 (DomainBed default)
CAP, STEPS, BS = 3000, 1500, 32
if SMOKE: CAP, STEPS, BS, TARGETS, SEEDS = 40, 1, 4, ['DeepDRiD', 'Messidor2'], [0, 1]
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, '| smoke:', SMOKE)

# ---------------- data ----------------
def load_all():
    t = pd.read_csv(f'{ROOT}/cache/cache_table.csv')
    n = os.path.getsize(f'{ROOT}/cache/img224.u8') // (224 * 224 * 3)
    assert n > t['idx'].max(), 'img224.u8 smaller than cache_table'
    mm = np.memmap(f'{ROOT}/cache/img224.u8', dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
    rng = np.random.RandomState(0)
    X, Y, D = [], [], []
    for di, name in enumerate(DOMS[:-1]):
        s = t[t.dataset == name].sort_values('idx')
        if len(s) > CAP:
            s = s.iloc[np.sort(rng.choice(len(s), CAP, replace=False))]
        X.append(np.asarray(mm[s['idx'].values])); Y.append(s['label'].values.astype(int)); D.append(np.full(len(s), di))
        print(f'  {name}: {len(s)} images')
    m = pd.read_csv(f'{ROOT}/cache/messidor2_table.csv')
    mm2 = np.memmap(f'{ROOT}/cache/img384_messidor2.u8', dtype=np.uint8, mode='r', shape=(len(m), 384, 384, 3))
    parts = []
    for i in range(0, len(m), 128):
        x = torch.from_numpy(np.asarray(mm2[i:i + 128])).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=224, mode='bilinear', antialias=True, align_corners=False)
        parts.append(x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy())
    X.append(np.concatenate(parts)); Y.append(m['label'].values.astype(int)); D.append(np.full(len(m), 5))
    print(f'  Messidor2: {len(m)} images')
    return np.concatenate(X), np.concatenate(Y), np.concatenate(D)

if 'X' not in globals():
    print('loading images (one time)...'); t0 = time.time()
    X, Y, D = load_all(); print(f'loaded {X.shape} in {time.time()-t0:.0f}s')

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
    m.heads = nn.Linear(768, 1 if arm == 'REG' else 5)
    nn.init.normal_(m.heads.weight, std=0.01); nn.init.zeros_(m.heads.bias)
    return m.to(dev)

def vit_forward(m, x, sb):   # final logits + logits of block sb (class token -> final LayerNorm -> same head)
    x = m._process_input(x); n = x.shape[0]
    x = torch.cat([m.class_token.expand(n, -1, -1), x], 1)
    x = m.encoder.dropout(x + m.encoder.pos_embedding)
    inter = None
    for i, blk in enumerate(m.encoder.layers):
        x = blk(x)
        if i == sb: inter = m.heads(m.encoder.ln(x)[:, 0])
    return m.heads(m.encoder.ln(x)[:, 0]), inter

def infer(m, tidx):
    m.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(tidx), 128):
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                outs.append(m(prep(X[tidx[i:i + 128]], False)).float().cpu())
    return torch.cat(outs)

def erm_metrics(o, yt):
    p = F.softmax(o, 1).numpy(); e = p @ np.arange(5)
    a = qwk(yt, p.argmax(1)); r_ = qwk(yt, np.digitize(e, [.5, 1.5, 2.5, 3.5]))
    return dict(qwk_argmax=a, qwk_round=r_, qwk=max(a, r_), oracle=fit_cuts(e, yt))

def reg_metrics(o, yt):
    s = o.squeeze(1).numpy()
    return dict(qwk=qwk(yt, (s[:, None] > FIXCUTS[None]).sum(1)), oracle=fit_cuts(s, yt))

def run(arm, target, SEED):
    import copy
    LRR = ARM_LR[arm]
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    g_of = {d: i for i, d in enumerate(src)}
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
    model = build(arm); ema = None
    if arm == 'ERM_EMA':
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters(): p.requires_grad_(False)
        sp = list(model.parameters()); tp = list(ema.parameters())
    bb = [p for n, p in model.named_parameters() if not n.startswith('heads')]
    opt = torch.optim.AdamW([{'params': bb, 'lr': LRR, 'weight_decay': 0.05}, {'params': list(model.heads.parameters()), 'lr': LRR * 10, 'weight_decay': 0.0}])
    base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    q = torch.full((ns,), 1.0 / ns, device=dev)
    t0 = time.time(); model.train()
    for step in range(STEPS):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, STEPS - warm)))
        for g, l in zip(opt.param_groups, base_lrs): g['lr'] = l * f
        dl = rng.randint(0, ns, BS); idx = np.array([pools[j][rng.randint(len(pools[j]))] for j in dl]); idx = np.sort(idx)
        x = prep(X[idx], True); y = torch.from_numpy(Y[idx]).to(dev)
        inter = None
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            if arm == 'SPSD': out, inter = vit_forward(model, x, int(rng.randint(0, 11)))   # random block 0..10 (all but the last)
            else: out = model(x)
        out = out.float()
        if arm == 'REG':
            loss = F.smooth_l1_loss(out.squeeze(1), y.float())
        elif arm == 'GDRO':
            gid = torch.from_numpy(np.array([g_of[d] for d in D[idx]])).to(dev)
            l_i = F.cross_entropy(out, y, reduction='none'); gl = torch.zeros(ns, device=dev); pres = torch.zeros(ns, device=dev)
            for g in range(ns):
                mk = gid == g
                if mk.any(): gl[g] = l_i[mk].mean(); pres[g] = 1.0
            q = q * torch.exp(GDRO_ETA * gl.detach() * pres); q = q / q.sum()
            loss = (q * gl).sum()
        else:
            loss = F.cross_entropy(out, y)
            if arm == 'SPSD':
                beta = BETA_T * (step + 1) / STEPS; yo = F.one_hot(y, 5).float()
                zt = beta * out.detach() + (1 - beta) * yo; zi = beta * inter.float() + (1 - beta) * yo
                loss = loss + LAM_SPSD * F.kl_div(F.log_softmax(zi, 1), F.softmax(zt, 1), reduction='batchmean')
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        if ema is not None:
            d = min(EMA_MAX, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_mul_(tp, d); torch._foreach_add_(tp, [p.detach() for p in sp], alpha=1 - d)
        if step == 19 or (step + 1) % 250 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx))}
    ev = ema if ema is not None else model
    r.update(reg_metrics(infer(ev, tidx), yt) if arm == 'REG' else erm_metrics(infer(ev, tidx), yt))
    r['secs'] = round(time.time() - t0)
    del model, opt, ema; torch.cuda.empty_cache()
    return r

sfx = '_smoke' if SMOKE else ''
jobs = [(a, tg, sd) for tg in TARGETS for sd in SEEDS for a in ARMS]
res = {}
for arm, tg, sd in jobs:
    fn = f'{OUT}/{arm}_{tg}_s{sd}{sfx}.json'
    if os.path.exists(fn): res[(arm, tg, sd)] = json.load(open(fn)); continue
    print(f'=== {arm} | target {tg} | seed {sd} ==='); r = run(arm, tg, sd); json.dump(r, open(fn, 'w')); res[(arm, tg, sd)] = r
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for a in OLD:   # earlier saved runs (Cell O)
    for tg in TARGETS:
        for sd in SEEDS:
            fn = f'{OUT}/{a}_{tg}_s{sd}{sfx}.json'
            if os.path.exists(fn): res[(a, tg, sd)] = json.load(open(fn))

# ---------------- comparison (rule fixed before any result) ----------------
ALL = OLD + ARMS
mean_q = lambda a, tg: float(np.mean([res[(a, tg, sd)]['qwk'] for sd in SEEDS if (a, tg, sd) in res] or [np.nan]))
T = pd.DataFrame({a: [mean_q(a, tg) for tg in TARGETS] for a in ALL}, index=TARGETS)
T.loc['MEAN'] = T.mean(); print('\nQWK, mean over seeds:\n', T.round(4).to_string())
others = [a for a in ALL if a != 'COMBO']
gaps = {a: float(T.loc['MEAN', 'COMBO'] - T.loc['MEAN', a]) for a in others}
wins = {a: int((T.loc[TARGETS, 'COMBO'] > T.loc[TARGETS, a]).sum()) for a in others}
print('\nCOMBO minus each arm (mean over targets):', {a: round(v, 4) for a, v in gaps.items()})
print('targets where COMBO wins (of %d):' % len(TARGETS), wins)
best = max(others, key=lambda a: T.loc['MEAN', a])
cA = bool(gaps[best] >= 0.01); cB = bool(all(w >= max(1, int(round(0.67 * len(TARGETS)))) for w in wins.values()))
print(f'(A) COMBO - best other arm ({best}) >= +0.01: {gaps[best]:+.4f} -> {"ok" if cA else "FAIL"}')
print(f'(B) COMBO beats every arm on >= 2/3 of targets -> {"ok" if cB else "FAIL"}')
print('\nRESULT:', 'COMBO HOLDS against all baselines' if (cA and cB) else 'COMBO DOES NOT clearly beat all baselines - discuss before continuing')
T.to_csv(f'{OUT}/summary_P{sfx}.csv')
