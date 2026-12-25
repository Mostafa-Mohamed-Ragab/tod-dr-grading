# Cell Q: (1) seeds 3,4 for ERM / ORD / COMBO / REG  (2) new arm REG_KD = regression + EMA-teacher distillation (seeds 0-4). Then paired comparison over 5 seeds
import os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_runs_L')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS_ALL = [0, 1, 2, 3, 4]; NEW_SEEDS = [3, 4]
ARMS = ['ERM', 'ORD', 'COMBO', 'REG', 'REG_KD']
LRR = 3e-5
EMA_MAX, LAM_KL, LAM_CDF = 0.995, 0.5, 1.0
CAP, STEPS, BS = 3000, 1500, 32
if SMOKE: CAP, STEPS, BS, TARGETS, SEEDS_ALL, NEW_SEEDS = 40, 1, 4, ['DeepDRiD', 'Messidor2'], [0, 1], [1]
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

def erm_metrics(o, yt):
    p = F.softmax(o, 1).numpy(); e = p @ np.arange(5)
    a = qwk(yt, p.argmax(1)); r_ = qwk(yt, np.digitize(e, [.5, 1.5, 2.5, 3.5]))
    return dict(qwk_argmax=a, qwk_round=r_, qwk=max(a, r_), oracle=fit_cuts(e, yt))

def score_metrics(o, c, yt):   # ordinal / regression arms: score vs cutpoints
    s = o.squeeze(1).numpy()
    return dict(qwk=qwk(yt, (s[:, None] > c[None]).sum(1)), oracle=fit_cuts(s, yt))

def run(arm, target, SEED):
    import copy
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
    model = build(arm); teacher = None
    if arm in ('COMBO', 'REG_KD'):
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters(): p.requires_grad_(False)
        sp = list(model.parameters()); tp = list(teacher.parameters())
    bb = [p for n, p in model.named_parameters() if not n.startswith('heads')]
    groups = [{'params': bb, 'lr': LRR, 'weight_decay': 0.05}, {'params': list(model.heads.parameters()), 'lr': LRR * 10, 'weight_decay': 0.0}]
    cut0 = nn.Parameter(torch.tensor(-1.5, device=dev)); craw = nn.Parameter(torch.full((3,), 0.5413, device=dev))
    if arm in ('ORD', 'COMBO'): groups.append({'params': [cut0, craw], 'lr': 1e-2, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    FIXC = torch.tensor(FIXCUTS, dtype=torch.float32, device=dev)
    cuts = lambda: cut0 + torch.cat([torch.zeros(1, device=dev), torch.cumsum(F.softplus(craw), 0)]) if arm in ('ORD', 'COMBO') else FIXC
    ks = torch.arange(4, device=dev)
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
        elif arm in ('REG', 'REG_KD'):
            loss = F.smooth_l1_loss(out.squeeze(1), y.float())
        else:   # ORD, COMBO: cumulative-link
            c = cuts(); zs = out.squeeze(1)[:, None] - c[None]
            loss = F.binary_cross_entropy_with_logits(zs, (y[:, None] > ks[None]).float())
        if teacher is not None:   # COMBO: learned cuts; REG_KD: fixed cuts. Same distillation form.
            c = cuts(); zs = out.squeeze(1)[:, None] - c[None]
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
        if step == 19 or (step + 1) % 250 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx))}
    if arm == 'ERM': r.update(erm_metrics(infer(model, tidx), yt))
    else: r.update(score_metrics(infer(model, tidx), (cuts().detach().cpu().numpy() if arm in ('ORD', 'COMBO') else FIXCUTS), yt))
    r['secs'] = round(time.time() - t0)
    del model, opt, teacher; torch.cuda.empty_cache()
    return r

sfx = '_smoke' if SMOKE else ''
fname = lambda a, tg, sd: f'{OUT}/{a}_{tg}_s{sd}{sfx}.json'
jobs = [(a, tg, sd) for sd in SEEDS_ALL for tg in TARGETS for a in ARMS if (a == 'REG_KD' or sd in NEW_SEEDS)]
for arm, tg, sd in jobs:
    if os.path.exists(fname(arm, tg, sd)): continue
    print(f'=== {arm} | target {tg} | seed {sd} ==='); r = run(arm, tg, sd); json.dump(r, open(fname(arm, tg, sd), 'w'))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

# ---------------- paired comparison over seeds (rule fixed before any result) ----------------
res = {(a, tg, sd): json.load(open(fname(a, tg, sd))) for a in ARMS for tg in TARGETS for sd in SEEDS_ALL if os.path.exists(fname(a, tg, sd))}
q = lambda a, tg, sd: res[(a, tg, sd)]['qwk']
have = lambda a: [sd for sd in SEEDS_ALL if all((a, tg, sd) in res for tg in TARGETS)]
print('\nseeds complete per arm:', {a: have(a) for a in ARMS})
T = pd.DataFrame({a: [np.mean([q(a, tg, sd) for sd in have(a)]) if have(a) else np.nan for tg in TARGETS] for a in ARMS}, index=TARGETS)
T.loc['MEAN'] = T.mean(); print('\nQWK, mean over complete seeds:\n', T.round(4).to_string())

def paired(a, b):
    S = [sd for sd in SEEDS_ALL if sd in have(a) and sd in have(b)]
    d = np.array([np.mean([q(a, tg, sd) - q(b, tg, sd) for tg in TARGETS]) for sd in S])
    if len(d) < 2: return dict(seeds=S, mean=float('nan'), sd=float('nan'), pos=0, n=len(d), ci=(float('nan'), float('nan')))
    from scipy import stats
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(seeds=S, per_seed=d.round(4).tolist(), mean=float(d.mean()), sd=float(d.std(ddof=1)), pos=int((d > 0).sum()), n=len(d), ci=(float(d.mean() - h), float(d.mean() + h)))
for a, b in [('COMBO', 'REG'), ('REG_KD', 'REG'), ('COMBO', 'REG_KD'), ('COMBO', 'ORD'), ('COMBO', 'ERM'), ('REG', 'ERM')]:
    r = paired(a, b); print(f'{a} - {b}: mean {r["mean"]:+.4f} | sd over seeds {r["sd"]:.4f} | 95% CI [{r["ci"][0]:+.4f}, {r["ci"][1]:+.4f}] | positive in {r["pos"]}/{r["n"]} seeds | per-seed {r.get("per_seed")}')
rc = paired('COMBO', 'REG'); rk = paired('REG_KD', 'REG')
cA = bool(rc['mean'] >= 0.01 and rc['pos'] >= max(1, rc['n'] - 1))
cB = bool(rk['mean'] >= 0.01)
print(f'\n(A) COMBO - REG >= +0.01 and positive in all but at most one seed: {"ok" if cA else "FAIL"}')
print(f'(B) distillation helps on a plain regression head too: REG_KD - REG >= +0.01: {"ok" if cB else "FAIL"}')
print('\nRESULT:', ('A and B hold: distillation is a general gain' if (cA and cB) else 'A holds, B fails: gain is specific to the ordinal head' if cA else 'A fails: COMBO is not reliably better than plain regression - discuss before continuing'))
T.to_csv(f'{OUT}/summary_Q{sfx}.csv')
