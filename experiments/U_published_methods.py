# Cell U: published DG methods re-implemented on our ViT-B protocol: GDRNet (MICCAI23), DRGen (Fishr+SWAD), DGM-DR (MIRO+SWAD). 6 targets x 3 seeds. Resumes from saved runs
import os, gc, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception:
    pass

ROOT = os.environ.get('PILOT_ROOT', '/content/drive/MyDrive/datasets')
BASE = os.environ.get('PILOT_BASE', f'{ROOT}/pldg_runs_full')            # our saved ERM/REG/REG_KD/COMBO runs
OUT = os.environ.get('PILOT_OUT', f'{ROOT}/pldg_runs_published')
SMOKE = os.environ.get('PILOT_SMOKE') == '1'
DOMS = ['APTOS', 'DDR', 'DeepDRiD', 'EyePACS', 'IDRiD', 'Messidor2']
TARGETS = ['DeepDRiD', 'IDRiD', 'Messidor2', 'EyePACS', 'APTOS', 'DDR']
SEEDS = [0, 1, 2]
LRR, EMA_MAX, LAM_KL, LAM_CDF = 3e-5, 0.995, 0.5, 1.0
STEPS, BS = 6000, 32
try:
    import psutil; RAM_GB = psutil.virtual_memory().total / 2 ** 30
except Exception:
    RAM_GB = 12.0
CAP = None if RAM_GB >= 24 else 10000          # per-domain cap only if RAM is small
if SMOKE: CAP, STEPS, BS, TARGETS, SEEDS = 40, 2, 4, ['DeepDRiD', 'Messidor2'], [0, 1, 2]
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


# ---------------- augmentation banks for GDRNet's FundusAug (additive overlays, built once) ----------------
import math, random
from torchvision.transforms import functional as TF
S = 224
NB = 8 if SMOKE else 1000
def _gb(x, k, sigma):            # gaussian blur with odd kernel k
    k = int(k) + (1 - int(k) % 2)
    return TF.gaussian_blur(x, [k, k], float(sigma)) if k > 1 else x
def halo_delta(mean_val):
    r_, g_, b_ = random.randint(80, 130), random.randint(200, 240), random.randint(145, 175)
    wr = [251/255, 141/255, 177/255, r_/255]; wg = [249/255, 238/255, 195/255, g_/255]; wb = [246/255, 238/255, 147/255, b_/255]
    brightness = np.random.uniform(0, 2); weight_hal = float(np.random.choice([1, 1.2, 1.5, 2], p=[0.8, 0.1, 0.05, 0.05]))
    num = random.randint(1, 3) if brightness >= 0.2 else random.randint(0, 3)
    w0 = random.randint(S // 2 - S // 8, S // 2 + S // 8); cx = cy = w0
    dia_a = S * (0.75 + 0.25 * random.random())
    Y, X = np.ogrid[:S, :S]; dist = torch.from_numpy(np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)).float().to(dev)
    mask_a = (dist <= int(dia_a / 2)).float() * mean_val
    dmax = 2 * int(np.sqrt(max(cx, S - cx) ** 2 + max(cy, S - cy) ** 2)) / S
    wb_ = 1.0 + (dmax - 1.0) * random.random()
    dia_b = S * wb_ + abs(max(cx - S / 2, cy - S / 2) + (S * 2 / 3 if num == 0 else S / 2))
    mask_b = (dist <= int(dia_b / 2)).float() * mean_val
    delta = (mask_a - mask_b).abs() * weight_hal
    dia = max(cx, S - cx, cy, S - cy) * 2; rad = int(abs(dia - dia_a)); sigma = 2 / 3 * rad + 0.01
    delta = _gb(delta[None], rad, sigma)[0]
    n = num if num in (0, 1, 2) else 1
    return torch.stack([wr[n] * delta, wg[n] * delta, wb[n] * delta])
def hole_delta(aver):
    if aver <= 0.25: return torch.zeros(3, S, S, device=dev)
    diam = random.randint(int(0.4 * S), int(0.9 * S))
    c = [random.randint(S // 4, S * 3 // 4), random.randint(S * 3 // 8, S * 5 // 8)]
    Y, X = np.ogrid[:S, :S]; circ = torch.from_numpy((np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2) <= int(diam / 2)).astype(np.float32)).to(dev)
    b = random.uniform(-0.26, -0.262); bf = random.uniform(b - 0.06 * aver, b - 0.05 * aver)
    rw, rh = random.randint(int(diam * 0.55), int(diam * 0.75)), random.randint(int(diam * 0.55), int(diam * 0.75))
    m = _gb((circ * bf)[None], max(rw, rh) | 1, 2 / 3 * max(rh, rw) * 1.2)[0]
    return torch.stack([m, m, m])
def spot_delta():
    tot = torch.zeros(3, S, S, device=dev); Y, X = np.ogrid[:S, :S]
    for _ in range(random.randint(5, 10)):
        rad = random.randint(math.ceil(0.01 * S), int(0.05 * S)); c = [random.randint(rad + 1, S - rad - 1), random.randint(rad + 1, S - rad - 1)]
        circ = torch.from_numpy((np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2) <= int(rad / 2)).astype(np.float32)).to(dev)
        k = 14 / 25 + (1.0 - rad / 25); beta = 0.5 + 1.0 * (rad / 25); t = math.exp(-beta * 0.3 * (rad / 25))
        sigma = (5 + 20 * (rad / 25)) * 2
        m = _gb((circ * k * (1 - t))[None], max(int(sigma / 5), 1) | 1, sigma)[0]
        tot = tot + torch.stack([m, m, m])
    return tot
BANKS = None
def build_banks():
    global BANKS
    if BANKS is not None: return
    t0 = time.time()
    BANKS = {'halo': torch.stack([halo_delta(random.uniform(0.25, 0.45)) for _ in range(NB)]).half(),
             'hole': torch.stack([hole_delta(random.uniform(0.2, 0.5)) for _ in range(NB)]).half(),
             'spot': torch.stack([spot_delta() for _ in range(NB)]).half()}
    print(f'  GDRNet augmentation banks built in {time.time()-t0:.0f}s')
def fundus_aug(x, P=0.5):
    """x: [B,3,H,W] in [0,1]. Sharpness -> Halo -> Hole -> Spot -> Blur (each with prob P per sample), then FOV mask."""
    B = x.shape[0]; mask = (x.max(1, keepdim=True)[0] > 0.04).float(); out = x.clone()
    for i in range(B):
        if random.random() < P: out[i] = TF.adjust_sharpness(out[i], float(np.random.uniform(0, 2)))
    for key in ('halo', 'hole', 'spot'):
        sel = (torch.rand(B, device=x.device) < P).float().view(B, 1, 1, 1)
        idx = torch.randint(0, NB, (B,), device=x.device)
        out = (out + sel * BANKS[key][idx].float()).clamp(0, 1)
    return out * mask      # Blur: sigma in [0.1, 3] gives kernel size 1 in the original code (identity), so it is omitted

def flip_norm(x):
    n = x.shape[0]
    for dim in (2, 3):
        m = (torch.rand(n, device=x.device) < 0.5).view(-1, 1, 1, 1); x = torch.where(m, x.flip(dim), x)
    return (x - MEAN) / STD

def simclr(f1, f2, T=0.1, base_T=0.07):
    """SupCon with no labels (SimCLR), 'all' mode, as in GDRNet's DahLoss. f1,f2: [B,D] normalized."""
    B = f1.shape[0]; z = torch.cat([f1, f2], 0); logits = z @ z.T / T
    logits = logits - logits.max(1, keepdim=True)[0].detach()
    self_mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    pos = torch.zeros(2 * B, 2 * B, device=z.device, dtype=torch.bool); ar = torch.arange(B, device=z.device)
    pos[ar, ar + B] = True; pos[ar + B, ar] = True
    exp = torch.exp(logits).masked_fill(self_mask, 0)
    logp = logits - torch.log(exp.sum(1, keepdim=True))
    return (-(T / base_T) * (logp * pos).sum(1) / pos.sum(1)).mean()

# ---------------- models ----------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        self.backbone = torchvision.models.vit_b_16(weights=None if SMOKE else 'IMAGENET1K_V1'); self.backbone.heads = nn.Identity()
        self.classifier = nn.Linear(768, 5); nn.init.normal_(self.classifier.weight, std=0.01); nn.init.zeros_(self.classifier.bias)
    def feats(self, x): return self.backbone(x)
    def forward(self, x): return self.classifier(self.backbone(x))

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

class VarEnc(nn.Module):           # MIRO: bias-only diagonal variance, channel-wise
    def __init__(self, c, init=0.1, eps=1e-5):
        super().__init__(); self.eps = eps; self.b = nn.Parameter(torch.full((1, 1, c), float(np.log(np.expm1(init - eps)))))
    def forward(self): return F.softplus(self.b) + self.eps

def run(arm, target, SEED):
    import copy
    tid = DOMS.index(target); src = [d for d in range(6) if d != tid]; ns = len(src)
    pools = [np.where(D == d)[0] for d in src]; tidx = np.where(D == tid)[0]
    torch.manual_seed(SEED); rng = np.random.RandomState(SEED); random.seed(SEED); np.random.seed(SEED)
    model = Net().to(dev)
    params = [{'params': model.backbone.parameters(), 'lr': LRR, 'weight_decay': 0.05}, {'params': model.classifier.parameters(), 'lr': LRR * 10, 'weight_decay': 0.0}]
    if arm == 'DGMDR':                                  # MIRO: frozen ImageNet oracle + variance encoders on all 12 block outputs
        pre = copy.deepcopy(model.backbone).eval()
        for p in pre.parameters(): p.requires_grad_(False)
        venc = nn.ModuleList([VarEnc(768) for _ in range(12)]).to(dev)
        params.append({'params': venc.parameters(), 'lr': LRR * 10, 'weight_decay': 0.0})
        st, pr = [], []
        for l in model.backbone.encoder.layers: l.register_forward_hook(lambda m, i, o: st.append(o) if model.training else None)
        for l in pre.encoder.layers: l.register_forward_hook(lambda m, i, o: pr.append(o))
    if arm == 'GDRNET':
        build_banks()
        cls_freq = np.mean([np.bincount(Y[p_], minlength=5) / len(p_) for p_ in pools], 0)      # class mix actually sampled (uniform over domains)
        cprob = cls_freq ** 0.5; cprob = cprob / cprob.sum(); cw_t = torch.tensor(1.0 / np.maximum(cprob, 1e-6), device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(params); base_lrs = [g['lr'] for g in opt.param_groups]; warm = max(1, STEPS // 15)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    swa_start = int(0.4 * STEPS); swa = None; n_swa = 0
    ema_var = {}; t0 = time.time(); model.train()
    for step in range(STEPS):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, STEPS - warm)))
        for g, l in zip(opt.param_groups, base_lrs): g['lr'] = l * f
        dl = rng.randint(0, ns, BS); idx = np.sort(np.array([pools[j][rng.randint(len(pools[j]))] for j in dl]))
        dom = torch.from_numpy(np.array([src.index(D[i]) for i in idx])).to(dev); y = torch.from_numpy(Y[idx]).to(dev)
        xr = torch.from_numpy(X[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
        if arm == 'GDRNET':
            alpha = 1 - step / STEPS
            x_new = flip_norm(fundus_aug(xr)); x_ori = flip_norm(xr)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                fe = model.feats(torch.cat([x_ori, x_new], 0))
            fe = fe.float(); f_ori, f_new = fe[:BS], fe[BS:]
            out = model.classifier(f_new)
            ce = F.cross_entropy(out, y, reduction='none'); cw = cw_t[y]
            loss_sup = (ce * cw).mean() / cw.mean()                               # domain weights are uniform (domain-uniform sampling), class weights as in DahLoss
            loss_un = simclr(F.normalize(f_ori, dim=1), F.normalize(f_new, dim=1))
            loss = (1 - alpha) * loss_sup + alpha * loss_un / 4.0
        else:
            x = prep(X[idx], True)
            if arm == 'DGMDR':
                st.clear(); pr.clear()
                with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                    fe = model.feats(x)
                    with torch.no_grad(): pre(x)
                fe = fe.float(); out = model.classifier(fe); loss = F.cross_entropy(out, y)
                reg = 0.
                for i_ in range(12):
                    v = venc[i_](); reg = reg + (((st[i_].float() - pr[i_].float()) ** 2) / v + v.log()).mean() / 2
                loss = loss + 1.0 * reg                                          # ld = 1.0 (DGM-DR best setting)
            else:                                                                 # DRGEN = Fishr + SWAD
                with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                    fe = model.feats(x)
                fe = fe.float(); out = model.classifier(fe); loss = F.cross_entropy(out, y)
                if step >= min(1500, STEPS // 4):
                    gi = (F.softmax(out, 1) - F.one_hot(y, 5).float())[:, :, None] * torch.cat([fe, torch.ones(BS, 1, device=dev)], 1)[:, None, :]
                    gi = gi.reshape(BS, -1); vars_ = {}
                    for d_ in range(ns):
                        mk = dom == d_
                        if int(mk.sum()) >= 2:
                            v_ = ((gi[mk] - gi[mk].mean(0, keepdim=True)) ** 2).mean(0)
                            prev = ema_var.get(d_); v_ = v_ if prev is None else 0.95 * prev + 0.05 * v_
                            ema_var[d_] = v_.detach(); vars_[d_] = v_
                    if len(vars_) >= 2:
                        mv = torch.stack(list(vars_.values())).mean(0)
                        pen = sum(((v_ - mv) ** 2).mean() for v_ in vars_.values()) / len(vars_)
                        loss = loss + 1000.0 * pen
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        if arm in ('DGMDR', 'DRGEN') and step >= swa_start and (step % 5 == 0):          # SWAD approximation: uniform weight averaging over the last 60% of training
            with torch.no_grad():
                sd = {k: v.detach().float() for k, v in model.state_dict().items()}
                if swa is None: swa = {k: v.clone() for k, v in sd.items()}
                else:
                    for k in swa: swa[k] += (sd[k] - swa[k]) / (n_swa + 1)
                n_swa += 1
        if step == 19 or (step + 1) % 1000 == 0:
            el = time.time() - t0; print(f'    step {step+1}/{STEPS} loss {loss.item():.3f} | {el:.0f}s, ETA {el/(step+1)*(STEPS-step-1):.0f}s', flush=True)
    if swa is not None:
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in swa.items()})
    yt = Y[tidx]; r = {'arm': arm, 'target': target, 'n': int(len(tidx)), 'steps': STEPS}
    r.update(erm_metrics(infer(model, tidx), yt)); r['secs'] = round(time.time() - t0)
    del model, opt; torch.cuda.empty_cache()
    return r

sfx = '_smoke' if SMOKE else ''
fname = lambda a, tg, sd: f'{OUT}/{a}_{tg}_s{sd}{sfx}.json'
bname = lambda a, tg, sd: f'{BASE}/{a}_{tg}_s{sd}{"_smoke" if SMOKE else ""}.json'
PUB = ['GDRNET', 'DGMDR', 'DRGEN']
jobs = [(a, tg, sd) for sd in SEEDS for a in PUB for tg in TARGETS]
for arm, tg, sd in jobs:
    if os.path.exists(fname(arm, tg, sd)): continue
    print(f'=== {arm} | target {tg} | seed {sd} ===', flush=True); r = run(arm, tg, sd); json.dump(r, open(fname(arm, tg, sd), 'w'))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

# ---------------- comparison (report-only: no pass/fail gate, nothing tuned after seeing results) ----------------
ALL = ['ERM', 'REG', 'REG_KD', 'COMBO'] + PUB
def load(a, tg, sd):
    f = fname(a, tg, sd) if a in PUB else bname(a, tg, sd)
    return json.load(open(f))['qwk'] if os.path.exists(f) else np.nan
M = {a: np.array([[load(a, tg, sd) for sd in SEEDS] for tg in TARGETS]) for a in ALL}      # [target, seed]
T = pd.DataFrame({a: np.nanmean(M[a], 1) for a in ALL}, index=TARGETS); T.loc['MEAN'] = T.mean()
print('\nQWK, mean over seeds', SEEDS, '\n', T.round(4).to_string())
from scipy import stats
print('\nCOMBO minus each other method (mean over targets, per seed; 95% t-interval over seeds):')
for a in ALL:
    if a == 'COMBO': continue
    d = (M['COMBO'] - M[a]); ok = np.isfinite(d).all(0)
    if ok.sum() < 2: continue
    sm = d[:, ok].mean(0); h = stats.t.ppf(0.975, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm))
    print(f'  vs {a:7s}: {sm.mean():+.4f} [{sm.mean()-h:+.4f}, {sm.mean()+h:+.4f}] | per-seed {np.round(sm, 4).tolist()} | COMBO ahead on {int((np.nanmean(d, 1) > 0).sum())}/6 targets')
T.to_csv(f'{OUT}/summary_U{sfx}.csv')
