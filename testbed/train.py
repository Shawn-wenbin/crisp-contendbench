"""Train a family of on-device next-intent (next-app) predictors on LSApp and export them to ONNX.
Usage: python train.py <variant> [epochs]
Variants: tf_l, tf_m, tf_s, tf_xs, gru_m, gru_s
"""
import sys, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); torch.manual_seed(0); np.random.seed(0)
import os; BF16 = os.environ.get('BF16', '0') == '1'   # set BF16=1 on CPUs with AMX / AVX512-BF16
D = np.load('data/lsapp_proc.npz'); META = json.load(open('data/meta.json'))
NA = META['n_apps'] + 1; NU = META['n_users']
CFG = {
    'tf_l':  dict(kind='tf', d=256, L=4, H=4, ff=1024, K=64, lr=5e-4, ep=12),
    'tf_m':  dict(kind='tf', d=128, L=2, H=4, ff=512,  K=32, lr=1e-3, ep=15),
    'tf_s':  dict(kind='tf', d=64,  L=2, H=2, ff=256,  K=16, lr=2e-3, ep=15),
    'tf_xs': dict(kind='tf', d=32,  L=1, H=2, ff=128,  K=8,  lr=3e-3, ep=15),
    'gru_m': dict(kind='gru', d=192, L=1, K=32, lr=1e-3, ep=15),
    'gru_s': dict(kind='gru', d=64,  L=1, K=16, lr=2e-3, ep=15),
}

class Embed(nn.Module):
    def __init__(s, d, K):
        super().__init__()
        s.app = nn.Embedding(NA, d, padding_idx=0); s.hour = nn.Embedding(24, d); s.dow = nn.Embedding(7, d)
        s.gap = nn.Embedding(16, d); s.user = nn.Embedding(NU, d); s.pos = nn.Parameter(torch.zeros(1, K, d))
        nn.init.normal_(s.pos, std=0.02)
    def forward(s, x, u):  # x: [B,4,K] (app, hour_next, dow_next, gap_next); u: [B]
        e = s.app(x[:, 0]) + s.hour(x[:, 1]) + s.dow(x[:, 2]) + s.gap(x[:, 3]) + s.user(u)[:, None, :]
        return e + s.pos

class Block(nn.Module):
    def __init__(s, d, H, ff, p):
        super().__init__()
        s.H = H; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.f1 = nn.Linear(d, ff); s.f2 = nn.Linear(ff, d); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.dp = nn.Dropout(p)
    def forward(s, h, bias):
        B, K, d = h.shape; hd = d // s.H
        q, k, v = s.qkv(s.n1(h)).split(d, dim=-1)
        q = q.reshape(B, K, s.H, hd).transpose(1, 2); k = k.reshape(B, K, s.H, hd).transpose(1, 2)
        v = v.reshape(B, K, s.H, hd).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd) + bias, dim=-1)
        z = (a @ v).transpose(1, 2).reshape(B, K, d)
        h = h + s.dp(s.o(z))
        return h + s.dp(s.f2(F.gelu(s.f1(s.n2(h)))))

class TFIntent(nn.Module):
    def __init__(s, d, L, H, ff, K, p=0.2):
        super().__init__()
        s.emb = Embed(d, K); s.blocks = nn.ModuleList([Block(d, H, ff, p) for _ in range(L)])
        s.nf = nn.LayerNorm(d); s.head = nn.Linear(d, NA); s.dp = nn.Dropout(p)
        s.register_buffer('causal', torch.triu(torch.full((K, K), -1e9), diagonal=1))
    def forward(s, x, u, last_only=False):
        h = s.dp(s.emb(x, u))
        bias = s.causal[None, None] + (x[:, 0] == 0).float()[:, None, None, :] * -1e9
        for b in s.blocks: h = b(h, bias)
        if last_only: h = h[:, -1]
        return s.head(s.nf(h))

class GRUIntent(nn.Module):
    def __init__(s, d, L, K, p=0.2):
        super().__init__()
        s.emb = Embed(d, K); s.rnn = nn.GRU(d, d, num_layers=L, batch_first=True); s.nf = nn.LayerNorm(d)
        s.head = nn.Linear(d, NA); s.dp = nn.Dropout(p)
    def forward(s, x, u, last_only=False):
        h, _ = s.rnn(s.dp(s.emb(x, u)))
        if last_only: h = h[:, -1]
        return s.head(s.nf(h))

def build(cfg):
    if cfg['kind'] == 'tf': return TFIntent(cfg['d'], cfg['L'], cfg['H'], cfg['ff'], cfg['K'])
    return GRUIntent(cfg['d'], cfg['L'], cfg['K'])

def feats_at(idx_next, K):
    """Context window ending at event idx_next-1 (inputs) predicting event idx_next; returns [N,4,K], uid, target."""
    app, hour, dow, gapb, uid = D['app'], D['hour'], D['dow'], D['gapb'], D['uid']
    ust = D['ustart'][uid[idx_next]]
    N = len(idx_next); X = np.zeros((N, 4, K), dtype=np.int64)
    for j in range(K):
        src = idx_next - K + j  # input event index
        ok = src >= ust
        s = np.where(ok, src, 0)
        X[:, 0, j] = np.where(ok, app[s], 0)
        nx = np.where(ok, s + 1, 0)  # context of the *next* event of each input position
        X[:, 1, j] = np.where(ok, hour[nx], 0); X[:, 2, j] = np.where(ok, dow[nx], 0); X[:, 3, j] = np.where(ok, gapb[nx], 0)
    return X, uid[idx_next].astype(np.int64), app[idx_next].astype(np.int64)

def eval_split(model, K, split_id, bs=512, sub=None):
    idx = np.where((D['split'] == split_id))[0]
    idx = idx[idx > D['ustart'][D['uid'][idx]]]  # need at least one history event
    if sub is not None: idx = np.sort(np.random.RandomState(1).choice(idx, sub, replace=False))
    X, U, Y = feats_at(idx, K); model.eval(); top = []
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=BF16):
        for i in range(0, len(idx), bs):
            lg = model(torch.from_numpy(X[i:i+bs]), torch.from_numpy(U[i:i+bs]), last_only=True).float()
            lg[:, 0] = -1e9; top.append(torch.topk(lg, 5, dim=-1).indices.numpy())
    top = np.concatenate(top); hit = (top == Y[:, None])
    return dict(acc1=float(hit[:, 0].mean()), hr3=float(hit[:, :3].any(1).mean()), hr5=float(hit.any(1).mean()),
                mrr5=float((hit / np.arange(1, 6)).sum(1).mean()), n=int(len(idx))), top

def train(name, epochs=None):
    cfg = CFG[name]; K = cfg['K']; ep = epochs or cfg['ep']
    model = build(cfg); opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0.01)
    # training windows: chunks of length K over each user's training events (stride K//2)
    tr_targets = []
    for u in range(len(D['ustart'])):
        s, e = D['ustart'][u], D['uend'][u]; ntr = s + int(np.sum(D['split'][s:e] == 0))
        for end in list(range(s + 2, ntr + 1, max(1, K // 2))) + [ntr]:  # window predicts events up to end-1
            if end >= s + 2: tr_targets.append(min(end, ntr) - 1)
    tr_targets = np.unique(np.array(tr_targets))
    nparams = sum(p.numel() for p in model.parameters())
    print(f'{name}: params={nparams/1e6:.3f}M windows={len(tr_targets)}', flush=True)
    best, best_state, bad = -1, None, 0
    steps = ep * math.ceil(len(tr_targets) / 64); sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg['lr'], total_steps=steps)
    ck = f'models/{name}_ckpt.pt'; start = 0; stopped = False
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False); model.load_state_dict(S['model']); opt.load_state_dict(S['opt'])
        sched.load_state_dict(S['sched']); start = S['ep'] + 1; best, best_state, bad = S['best'], S['best_state'], S['bad']
        stopped = S.get('stopped', False); np.random.seed(1000 + start); print('resume at epoch', start, flush=True)
    for e in range(start, ep):
        if stopped: break
        model.train(); perm = np.random.permutation(tr_targets); t0 = time.time(); tl = 0
        for i in range(0, len(perm), 64):
            last = perm[i:i+64]
            # inputs: window whose last input is event last-1, targets at all positions = next events
            X, U, _ = feats_at(last, K)
            # per-position targets: app of event (last-K+1+j)
            tgt = np.zeros((len(last), K), dtype=np.int64)
            ust = D['ustart'][D['uid'][last]]
            for j in range(K):
                src = last - K + j + 1
                ok = (src >= ust + 1)
                tgt[:, j] = np.where(ok, D['app'][np.where(ok, src, 0)], 0)
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=BF16):
                lg = model(torch.from_numpy(X), torch.from_numpy(U)).float()
            loss = F.cross_entropy(lg.reshape(-1, NA), torch.from_numpy(tgt).reshape(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item()
        m, _ = eval_split(model, K, 1, sub=6000)
        print(f'  ep{e} loss={tl/ (len(perm)/64):.4f} val_acc1={m["acc1"]:.4f} hr3={m["hr3"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if m['acc1'] > best: best, best_state, bad = m['acc1'], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: bad += 1
        stopped = bad >= 5
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=e, best=best,
                        best_state=best_state, bad=bad, stopped=stopped), ck)
    model.load_state_dict(best_state)
    mt, top = eval_split(model, K, 2); mv, _ = eval_split(model, K, 1)
    print(f'{name} TEST {mt}', flush=True)
    np.save(f'models/{name}_test_top5.npy', top)
    json.dump(dict(cfg=cfg, params=nparams, val=mv, test=mt), open(f'models/{name}_metrics.json', 'w'), indent=1)
    torch.save(best_state, f'models/{name}.pt')
    # export last-position ONNX graph (batch 1)
    model.eval()
    class Wrap(nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x, u): return s.m(x, u, last_only=True)
    x = torch.zeros(1, 4, K, dtype=torch.int64); u = torch.zeros(1, dtype=torch.int64)
    torch.onnx.export(Wrap(model), (x, u), f'models/{name}_fp32.onnx', input_names=['x', 'u'], output_names=['logits'],
                      opset_version=17, dynamo=False,
                      dynamic_axes={'x': {0: 'b'}, 'u': {0: 'b'}, 'logits': {0: 'b'}})
    print('exported', name, flush=True)

if __name__ == '__main__':
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
