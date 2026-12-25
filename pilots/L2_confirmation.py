# Cell L2: confirmation (3 seeds x 4 targets) of ERM vs ORD vs ORD + per-domain cutpoint offsets, 224px. Reuses seed-0 results from Cell L if present
import os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_runs_L')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['Messidor2', 'EyePACS', 'APTOS', 'DDR']   # held-out domains to test
SEEDS = [0, 1, 2]
ARMS = ['ERM', 'ORD', 'OURS']
CAP, STEPS, BS = 3000, 1500, 32
LR = 3e-5
if SMOKE: CAP, STEPS, BS, TARGETS, SEEDS = 40, 1, 4, ['Messidor2', 'APTOS'], [0, 1]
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

def run(arm, target, SEED):
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
    model = build(arm)
    bb = [p for n, p in model.named_parameters() if not n.startswith('heads')]
    groups = [{'params': bb, 'lr': LR, 'weight_decay': 0.05}, {'params': list(model.heads.parameters()), 'lr': LR * 10, 'weight_decay': 0.0}]
    cut0 = nn.Parameter(torch.tensor(-1.5, device=dev)); craw = nn.Parameter(torch.full((3,), 0.5413, device=dev)); delta = nn.Parameter(torch.zeros(ns, device=dev))
    if arm != 'ERM': groups.append({'params': [cut0, craw], 'lr': 1e-2, 'weight_decay': 0.0})
    if arm == 'OURS': groups.append({'params': [delta], 'lr': 1e-2, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    cuts = lambda: cut0 + torch.cat([torch.zeros(1, device=dev), torch.cumsum(F.softplus(craw), 0)])
    ks = torch.arange(4, device=dev)
    t0 = time.time(); model.train()
    for step in range(STEPS):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, STEPS - warm)))
        for g, l in zip(opt.param_groups, base_lrs): g['lr'] = l * f
        dl = rng.randint(0, ns, BS); idx = np.array([pools[j][rng.randint(len(pools[j]))] for j in dl])
        order = np.argsort(idx); idx, dl = idx[order], dl[order]
        x = prep(X[idx], True); y = torch.from_numpy(Y[idx]).to(dev); dlt = torch.from_numpy(dl).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            out = model(x)
        out = out.float()
        if arm == 'ERM':
            loss = F.cross_entropy(out, y)
        else:
            s = out.squeeze(1); z = s[:, None] - cuts()[None]
            if arm == 'OURS': z = z - (delta - delta.mean())[dlt][:, None]
            loss = F.binary_cross_entropy_with_logits(z, (y[:, None] > ks[None]).float())
            if arm == 'OURS': loss = loss + 1e-3 * (delta ** 2).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        if step == 19 or (step + 1) % 250 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(tidx), 128):
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                outs.append(model(prep(X[tidx[i:i + 128]], False)).float().cpu())
    o = torch.cat(outs); yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx)), 'secs': round(time.time() - t0)}
    if arm == 'ERM':
        p = F.softmax(o, 1).numpy(); e = p @ np.arange(5)
        r['qwk_argmax'] = qwk(yt, p.argmax(1)); r['qwk_round'] = qwk(yt, np.digitize(e, [.5, 1.5, 2.5, 3.5]))
        r['qwk'] = max(r['qwk_argmax'], r['qwk_round']); r['oracle'] = fit_cuts(e, yt)
    else:
        s = o.squeeze(1).numpy(); c = cuts().detach().cpu().numpy()
        r['qwk'] = qwk(yt, (s[:, None] > c[None]).sum(1)); r['oracle'] = fit_cuts(s, yt)
        r['cuts'] = c.round(3).tolist()
        r['delta'] = dict(zip([DOMS[d] for d in src], (delta - delta.mean()).detach().cpu().numpy().round(3).tolist()))
    del model, opt; torch.cuda.empty_cache()
    return r

res = {}
for tg in TARGETS:
    for sd in SEEDS:
        for arm in ARMS:
            fn = f'{OUT}/{arm}_{tg}_s{sd}{"_smoke" if SMOKE else ""}.json'
            if os.path.exists(fn): res[(arm, tg, sd)] = json.load(open(fn)); print('cached', arm, tg, sd); continue
            print(f'=== {arm} | target {tg} | seed {sd} ==='); r = run(arm, tg, sd); json.dump(r, open(fn, 'w')); res[(arm, tg, sd)] = r
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('delta', 'cuts')})

# ---------------- verdict (rule fixed before any result) ----------------
rows = []
for tg in TARGETS:
    g = lambda a: np.mean([res[(a, tg, sd)]['qwk'] for sd in SEEDS])
    ds = np.mean([np.std(list(res[('OURS', tg, sd)]['delta'].values())) for sd in SEEDS])
    rows.append(dict(target=tg, ERM=g('ERM'), ORD=g('ORD'), OURS=g('OURS'), OURS_minus_ERM=g('OURS') - g('ERM'), OURS_minus_ORD=g('OURS') - g('ORD'), delta_std=float(ds)))
T = pd.DataFrame(rows); print('\n', T.round(4).to_string(index=False))
per_seed = [np.mean([res[('OURS', tg, sd)]['qwk'] - res[('ERM', tg, sd)]['qwk'] for tg in TARGETS]) for sd in SEEDS]
print('per-seed mean(OURS-ERM):', np.round(per_seed, 4), '| mean %.4f sd %.4f' % (np.mean(per_seed), np.std(per_seed)))
c1 = T.OURS_minus_ERM.mean() >= 0.02; n_pos = int((T.OURS_minus_ERM > 0).sum()); c2 = n_pos >= 3
c3 = T.OURS_minus_ORD.mean() >= 0.01; c4 = T.delta_std.mean() >= 0.10
print(f'\n(1) mean(OURS-ERM) >= +0.02 : {T.OURS_minus_ERM.mean():+.4f} -> {"ok" if c1 else "FAIL"}')
print(f'(2) OURS > ERM on >= 3 of {len(T)} targets: {n_pos}/{len(T)} -> {"ok" if c2 else "FAIL"}')
print(f'(3) mean(OURS-ORD) >= +0.01: {T.OURS_minus_ORD.mean():+.4f} -> {"ok" if c3 else "FAIL"}')
print(f'(4) mean std of learned offsets >= 0.10: {T.delta_std.mean():.3f} -> {"ok" if c4 else "FAIL"}')
print('\nVERDICT:', 'GO (the gain survives 3 seeds x 4 targets)' if (c1 and c2 and c3 and c4) else 'NO-GO (close the idea for good)')
T.to_csv(f'{OUT}/summary_L2{"_smoke" if SMOKE else ""}.csv', index=False)
