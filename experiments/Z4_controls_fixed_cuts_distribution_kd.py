# Cell Z4: controls for the mechanism and for the novelty claim (ViT-B/16, seeds 0-2, 6 targets). Two new arms with the SAME recipe as TOD: TODFIX = TOD with the cutpoints fixed at 0.5/1.5/2.5/3.5 instead of learned; TODDIST = learned cutpoints but the teacher is distilled on the grade DISTRIBUTION (KL, weight 1.0, set before running) instead of on the per-threshold probabilities. Compared with the ORD and TOD runs of Cell Y (same folder logic). Seed-major, resumable: stop after any seed. About 6.5 min per run, 12 runs per seed, about 1.3 h per seed.
import os
import os, gc, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_runs_ctrl')
MECH = os.environ.get('PILOT_MECH', f'{ROOT}/pldg_runs_mech')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2]
NEW = ['TODFIX', 'TODDIST']
LAM_DIST = 1.0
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
if dev == 'cuda':  # the fused attention kernels crashed (illegal memory access) on this Colab runtime; use the plain math kernel (same recipe, slower)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)
if dev == 'cuda': print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0), '| mem GB', round(torch.cuda.get_device_properties(0).total_memory / 2**30))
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

def calib(s, c, y, nb=15):
    sig = lambda z: 1 / (1 + np.exp(-z)); G = sig(s[:, None] - c[None])            # P(y > k), k = 0..3
    P = np.concatenate([1 - G[:, :1], G[:, :-1] - G[:, 1:], G[:, -1:]], 1).clip(1e-7, 1)  # class probabilities
    def ece(conf, hit):
        b = np.minimum((conf * nb).astype(int), nb - 1); e = 0.0
        for k in range(nb):
            m = b == k
            if m.any(): e += m.mean() * abs(conf[m].mean() - hit[m].mean())
        return float(e)
    pr, ref = G[:, 1], (y >= 2).astype(float)                                       # referable DR = P(y >= 2)
    top = P.argmax(1)
    return dict(ece_ref=ece(pr, ref), brier_ref=float(((pr - ref) ** 2).mean()), ece_top=ece(P.max(1), (top == y).astype(float)),
                nll=float(-np.log(P[np.arange(len(y)), y]).mean()))


def class_probs(z):    # z = score - cuts, shape [n, 4]; returns class probabilities [n, 5]
    G = torch.sigmoid(z)
    return torch.cat([1 - G[:, :1], G[:, :-1] - G[:, 1:], G[:, -1:]], 1).clamp_min(1e-7)

def run(arm, target, SEED):
    import copy
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
    model = build(arm)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    sp = list(model.parameters()); tp = list(teacher.parameters())
    bb = [p for n, p in model.named_parameters() if not n.startswith('heads')]
    groups = [{'params': bb, 'lr': LRR, 'weight_decay': 0.05}, {'params': list(model.heads.parameters()), 'lr': LRR * 10, 'weight_decay': 0.0}]
    cut0 = nn.Parameter(torch.tensor(-1.5, device=dev)); craw = nn.Parameter(torch.full((3,), 0.5413, device=dev))
    if arm == 'TODDIST': groups.append({'params': [cut0, craw], 'lr': 1e-2, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    fixc = torch.tensor(FIXCUTS, device=dev, dtype=torch.float32)
    cuts = (lambda: cut0 + torch.cat([torch.zeros(1, device=dev), torch.cumsum(F.softplus(craw), 0)])) if arm == 'TODDIST' else (lambda: fixc)
    ks = torch.arange(4, device=dev)
    t0 = time.time(); model.train(); traj = []
    for step in range(STEPS):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, STEPS - warm)))
        for g, l in zip(opt.param_groups, base_lrs): g['lr'] = l * f
        dl = rng.randint(0, ns, BS); idx = np.array([pools[j][rng.randint(len(pools[j]))] for j in dl]); idx = np.sort(idx)
        x = prep(X[idx], True); y = torch.from_numpy(Y[idx]).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            out = model(x)
        out = out.float(); c = cuts(); zs = out.squeeze(1)[:, None] - c[None]
        loss = F.binary_cross_entropy_with_logits(zs, (y[:, None] > ks[None]).float())
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            tout = teacher(prep(X[idx], False))
        tz = tout.float().squeeze(1)[:, None] - c.detach()[None]; lam = min(1.0, (step + 1) / (0.2 * STEPS))
        if arm == 'TODFIX':    # same distillation as TOD (per-threshold probabilities), cutpoints fixed
            pt = torch.sigmoid(tz); ps = torch.sigmoid(zs)
            loss = loss + lam * (LAM_KL * F.binary_cross_entropy_with_logits(zs, pt) + LAM_CDF * ((ps - pt) ** 2).sum(1).mean())
        else:                  # TODDIST: learned cutpoints, distillation on the grade distribution (KL teacher || student)
            Pt = class_probs(tz); Ps = class_probs(zs)
            loss = loss + lam * LAM_DIST * (Pt * (Pt.log() - Ps.log())).sum(1).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        if arm == 'TODDIST' and (step + 1) % max(1, STEPS // 24) == 0: traj.append(cuts().detach().cpu().tolist())
        d = min(EMA_MAX, (step + 1) / (step + 10))
        with torch.no_grad():
            torch._foreach_mul_(tp, d); torch._foreach_add_(tp, [p.detach() for p in sp], alpha=1 - d)
        if step == 19 or (step + 1) % 1000 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx)), 'steps': STEPS}
    o = infer(model, tidx); c_ = cuts().detach().cpu().numpy(); r.update(score_metrics(o, c_, yt)); r.update(calib(o.squeeze(1).numpy(), c_, yt))
    r['cuts_final'] = c_.tolist(); r['traj'] = traj
    r['secs'] = round(time.time() - t0)
    del model, opt, teacher; torch.cuda.empty_cache()
    return r

sfx = '_smoke' if SMOKE else ''
fname = lambda a, tg, sd: f'{OUT}/{a}_{tg}_s{sd}{sfx}.json'
mname = lambda a, tg, sd: f'{MECH}/{a}_{tg}_s{sd}{sfx}.json'
jobs = [(a_, tg, sd) for sd in SEEDS for tg in TARGETS for a_ in NEW]
for arm, tg, sd in jobs:
    if os.path.exists(fname(arm, tg, sd)): continue
    print(f'=== {arm} | target {tg} | seed {sd} ===', flush=True); r = run(arm, tg, sd); json.dump(r, open(fname(arm, tg, sd), 'w'))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('traj', 'cuts_final')}, flush=True)

# ---------------- analysis (report-only; ORD and TOD come from Cell Y: same recipe, same seeds) ----------------
ARMS = ['ORD', 'COMBO'] + NEW
def get(a, tg, sd):
    f = mname(a, tg, sd) if a in ('ORD', 'COMBO') else fname(a, tg, sd)
    return json.load(open(f)) if os.path.exists(f) else None
res = {(a, tg, sd): get(a, tg, sd) for a in ARMS for tg in TARGETS for sd in SEEDS}
S = [sd for sd in SEEDS if all(res[(a, tg, sd)] is not None for a in ARMS for tg in TARGETS)]
print('\ncomplete seeds (all 6 targets, all 4 arms):', S)
def drift(r):
    t = np.array(r['traj']); h = t[len(t) // 2:]; return float(np.abs(np.diff(h, axis=0)).mean()) if len(t) > 3 else float('nan')
M = {'qwk': lambda r: r['qwk'], 'ece_ref': lambda r: r['ece_ref'], 'brier_ref': lambda r: r['brier_ref'], 'ece_top': lambda r: r['ece_top'], 'nll': lambda r: r['nll']}
if S:
    rows = []
    for m, f in M.items():
        v = {a: np.array([[f(res[(a, tg, sd)]) for sd in S] for tg in TARGETS]) for a in ARMS}   # [targets, seeds]
        row = [m] + [v[a].mean() for a in ARMS]
        for a in NEW:
            d = v[a] - v['COMBO']; row += [d.mean(), int((d > 0).sum()), int((d < 0).sum())]
        rows.append(row)
    cols = ['metric', 'ORD', 'TOD', 'TODFIX', 'TODDIST'] + [f'{a}-TOD {k}' for a in NEW for k in ('diff', 'n_higher', 'n_lower')]
    print(pd.DataFrame(rows, columns=cols).round(4).to_string(index=False))
    for a in NEW:
        dq = np.array([[res[(a, tg, sd)]['qwk'] - res[('COMBO', tg, sd)]['qwk'] for tg in TARGETS] for sd in S])
        print(f'{a} minus TOD, QWK: mean {dq.mean():+.4f} | per-seed means {np.round(dq.mean(1), 4).tolist()} | per-target means {np.round(dq.mean(0), 4).tolist()}')
    for a in ('ORD', 'COMBO', 'TODDIST'):
        print(a, 'cutpoint drift (2nd half, mean over runs):', round(float(np.mean([drift(res[(a, tg, sd)]) for tg in TARGETS for sd in S])), 4), '| final cutpoints:', np.mean([res[(a, tg, sd)]['cuts_final'] for tg in TARGETS for sd in S], 0).round(2).tolist())
    print('\nReading guide: TODFIX below TOD = learned cutpoints help; TODFIX about equal to TOD = the gain comes from distillation, not from learned cutpoints (report that plainly). TODDIST below TOD = distilling per-threshold probabilities beats distilling the grade distribution; about equal = no evidence for the difference. Report descriptively (3 seeds); do not claim more than the paired counts support.')
    pd.DataFrame(rows, columns=cols).to_csv(f'{OUT}/summary_Z4{sfx}.csv', index=False)
