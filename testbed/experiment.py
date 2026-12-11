"""CRISP testbed pipeline. Run from this directory (root required for `run`):

    python experiment.py prep                     # LSApp -> sequences
    python train.py <tf_xs|tf_s|tf_m|tf_l|gru_s>  # train one model version (PyTorch, separate file)
    python experiment.py post                     # quantise, ensembles, accuracy, isolated latency
    python experiment.py menu                     # Pareto menu + experiment configuration
    python experiment.py run --policy crisp --scen moderate --seed 1 --T 45 --D 5.0 --budget 10.0 --rate 25 --out res/x.npz
    python experiment.py tables                   # tail tables from profiling runs
    python experiment.py analyze                  # tables and figures from live runs
    python experiment.py reproduce                # the whole paper, end to end
"""
import os, sys, subprocess


def cmd_prep(argv):
    """LSApp -> per-user chronological sequences (data/lsapp_proc.npz)."""
    import numpy as np, pandas as pd, json

    df = pd.read_csv('data/lsapp.tsv', sep='\t')
    df = df[df.event_type == 'Opened'].copy()
    df['ts'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['user_id', 'ts'], kind='mergesort')
    # collapse consecutive re-openings of the same app (standard next-app protocol)
    prev_app = df.groupby('user_id')['app_name'].shift(1)
    df = df[df.app_name != prev_app].copy()

    apps = sorted(df.app_name.unique())
    app2id = {a: i + 1 for i, a in enumerate(apps)}   # 0 = padding
    df['app'] = df.app_name.map(app2id).astype(np.int32)
    users = sorted(df.user_id.unique())
    u2id = {u: i for i, u in enumerate(users)}
    df['uid'] = df.user_id.map(u2id).astype(np.int32)
    df['hour'] = df.ts.dt.hour.astype(np.int16)
    df['dow'] = df.ts.dt.dayofweek.astype(np.int16)
    t = df.ts.astype('int64') // 10**9
    df['tsec'] = t.astype(np.int64)
    gap = df.groupby('uid')['tsec'].diff().fillna(10**6).clip(lower=0)
    # log-scale gap buckets (0..15)
    df['gapb'] = np.clip(np.floor(np.log2(gap.values + 1)), 0, 15).astype(np.int16)

    # per-user chronological split 70/10/20
    split = np.zeros(len(df), dtype=np.int8)
    starts, ends = [], []
    pos = 0
    for uid, g in df.groupby('uid', sort=True):
        n = len(g)
        a, b = int(0.7 * n), int(0.8 * n)
        s = np.zeros(n, dtype=np.int8); s[a:b] = 1; s[b:] = 2
        split[pos:pos + n] = s
        starts.append(pos); ends.append(pos + n); pos += n
    df['split'] = split

    print('events after dedup:', len(df), 'users:', len(users), 'apps:', len(apps))
    print('split counts:', np.bincount(split))
    np.savez_compressed('data/lsapp_proc.npz', app=df.app.values, uid=df.uid.values, hour=df.hour.values,
                        dow=df.dow.values, gapb=df.gapb.values, tsec=df.tsec.values, split=split,
                        ustart=np.array(starts), uend=np.array(ends))
    json.dump({'apps': apps, 'n_apps': len(apps), 'n_users': len(users)}, open('data/meta.json', 'w'), indent=1)


def cmd_post(argv):
    """INT8 quantisation, ensembles, accuracy of all candidates, isolated latency (models/candidates.json)."""
    import os, sys, json, time, numpy as np, onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    args = list(argv); out = 'models/candidates.json'
    if '--out' in args: i = args.index('--out'); out = args[i + 1]; args = args[:i] + args[i + 2:]
    NEURAL = args or ['tf_l', 'tf_m', 'tf_s', 'tf_xs', 'gru_s']
    D = np.load('data/lsapp_proc.npz'); META = json.load(open('data/meta.json')); NA = META['n_apps'] + 1

    def feats_at(idx_next, K):
        app, hour, dow, gapb, uid = D['app'], D['hour'], D['dow'], D['gapb'], D['uid']
        ust = D['ustart'][uid[idx_next]]; N = len(idx_next); X = np.zeros((N, 4, K), dtype=np.int64)
        for j in range(K):
            src = idx_next - K + j; ok = src >= ust; s = np.where(ok, src, 0); nx = np.where(ok, s + 1, 0)
            X[:, 0, j] = np.where(ok, app[s], 0); X[:, 1, j] = np.where(ok, hour[nx], 0)
            X[:, 2, j] = np.where(ok, dow[nx], 0); X[:, 3, j] = np.where(ok, gapb[nx], 0)
        return X, uid[idx_next].astype(np.int64), app[idx_next].astype(np.int64)

    def split_idx(s):
        idx = np.where(D['split'] == s)[0]; return idx[idx > D['ustart'][D['uid'][idx]]]

    if not os.path.exists('data/test_inputs.npz'):
        for s, nm in ((1, 'val'), (2, 'test')):
            idx = split_idx(s); X, U, Y = feats_at(idx, 64); perm = np.random.RandomState(s).permutation(len(idx))
            np.savez_compressed(f'data/{nm}_inputs.npz', X=X[perm], U=U[perm], Y=Y[perm], idx=idx[perm])
    NU = META['n_users']
    if not os.path.exists('models/markov.npz'):
        Tu = np.zeros((NU, NA, NA), np.float32); tr = np.where(D['split'] == 0)[0]; tr = tr[tr > D['ustart'][D['uid'][tr]]]
        np.add.at(Tu, (D['uid'][tr], D['app'][tr - 1], D['app'][tr]), 1.0)
        Tg = Tu.sum(0); Tu /= np.maximum(Tu.sum(2, keepdims=True), 1); Tg /= np.maximum(Tg.sum(1, keepdims=True), 1)
        np.savez_compressed('models/markov.npz', Tu=Tu.astype(np.float32), Tg=Tg.astype(np.float32))
    Z = np.load('models/markov.npz'); Tu, Tg = Z['Tu'], Z['Tg']
    for n in NEURAL:
        if not os.path.exists(f'models/{n}_int8.onnx'):
            quantize_dynamic(f'models/{n}_fp32.onnx', f'models/{n}_int8.onnx', weight_type=QuantType.QInt8)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    import runtime as rt
    res = {}; cands = [f'{n}_{q}' for n in NEURAL for q in ('fp32', 'int8')] + ['markov']; LG = {}
    ENS = {k: v for k, v in rt.ENSEMBLES.items() if all(c in cands for c in v)}
    for nm, sub in (('val', 10000), ('test', None)):
        Z = np.load(f'data/{nm}_inputs.npz'); X, U, Y = Z['X'][:sub], Z['U'][:sub], Z['Y'][:sub]
        for c in cands:
            if c == 'markov':
                a = X[:, 0, -1]; lg = Tu[U, a] + 0.05 * Tg[a]
            else:
                s = ort.InferenceSession(f'models/{c}.onnx', so, providers=['CPUExecutionProvider']); K = s.get_inputs()[0].shape[2]
                lg = np.concatenate([s.run(None, {'x': X[i:i + 256, :, -K:], 'u': U[i:i + 256]})[0] for i in range(0, len(Y), 256)])
            lg[:, 0] = -1e9; LG[c] = lg
        for e, comps in ENS.items(): LG[e] = np.log(sum(rt._softmax(LG[c]) for c in comps) / len(comps) + 1e-12)
        for c in cands + list(ENS):
            top = np.argsort(-LG[c], axis=1)[:, :5]; hit = top == Y[:, None]
            res.setdefault(c, {})[nm] = dict(acc1=float(hit[:, 0].mean()), hr3=float(hit[:, :3].any(1).mean()),
                                            hr5=float(hit.any(1).mean()), n=int(len(Y)))
            print(nm, c, res[c][nm], flush=True)
    cands = cands + list(ENS)
    Z = np.load('data/val_inputs.npz'); X, U = Z['X'], Z['U']; runners, Ks = rt.load_menu(cands)
    for j, c in enumerate(cands):
        xs = [np.ascontiguousarray(X[i:i + 1, :, -Ks[j]:]) for i in range(400)]
        for i in range(50): runners[j](xs[i], U[i:i + 1])
        lat = []
        for r in range(3):
            for i in range(400):
                t0 = time.perf_counter(); runners[j](xs[i], U[i:i + 1]); lat.append((time.perf_counter() - t0) * 1e3)
        lat = np.array(lat); res[c]['lat'] = dict(p50=float(np.median(lat)), mean=float(lat.mean()),
                                                  p95=float(np.percentile(lat, 95)), p99=float(np.percentile(lat, 99)))
        print(c, res[c]['lat'], flush=True)
    json.dump(res, open(out, 'w'), indent=1)
    open('models/host.txt', 'w').write([l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0])


def cmd_menu(argv):
    """Pareto-filter candidates into the runtime menu; write the experiment configuration."""
    import sys, json, os, numpy as np
    cin = argv[0] if len(argv) > 0 else 'models/candidates.json'
    mout = argv[1] if len(argv) > 1 else 'models/menu.json'
    C = json.load(open(cin))
    rows = sorted([(n, C[n]['val']['acc1'], C[n]['lat']['p50']) for n in C if C[n].get('lat')], key=lambda r: r[2])
    menu, best = [], -1.0
    for n, a, l in rows:
        if a > best + 0.002: menu.append(n); best = a
    tau = np.array([C[n]['lat']['p50'] for n in menu]); tmax = float(tau[np.argmax([C[n]['val']['acc1'] for n in menu])])
    lcls = [0 if t < 0.02 else (2 if t >= 0.4 * tmax else 1) for t in tau]   # lookup / short / long
    params = []
    for n in menu:
        f = f"models/{n.rsplit('_', 1)[0]}_metrics.json"
        params.append(json.load(open(f))['params'] if os.path.exists(f) else 0)
    M = dict(names=menu, lclass_length=lcls, val_acc1=[C[n]['val']['acc1'] for n in menu], val_hr3=[C[n]['val']['hr3'] for n in menu],
             test_acc1=[C[n]['test']['acc1'] for n in menu], test_hr3=[C[n]['test']['hr3'] for n in menu],
             tau0=tau.tolist(), p99_iso=[C[n]['lat']['p99'] for n in menu], lclass=list(range(len(menu))), params=params)  # one tail table per version
    json.dump(M, open(mout, 'w'), indent=1); print('menu', list(zip(menu, np.round(tau, 3), lcls)))
    if mout == 'models/menu.json':   # experiment configuration used in the paper
        cfg = dict(tau_max=tmax, D=5.0, D_list=[2.0, 5.0, 12.0], B=10.0, B_list=[5.0, 10.0, 20.0], rate=25.0, alpha=0.02,
                   budget_unit='tokens/s (BOOST=1, RT=2 per request)')
        json.dump(cfg, open('models/exp_config.json', 'w'), indent=1); print('exp_config', cfg)


def cmd_run(argv):
    """One live run: foreground UI loop + background contention + intent-prediction service."""
    import os, sys, time, json, pickle, argparse, math, numpy as np
    import runtime as rt

    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default='crisp'); ap.add_argument('--scen', default='moderate')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--T', type=float, default=90)
    ap.add_argument('--D', type=float, default=10.0); ap.add_argument('--alpha', type=float, default=0.02)
    ap.add_argument('--budget', type=float, default=30.0); ap.add_argument('--rate', type=float, default=25.0)
    ap.add_argument('--inputs', default='data/test_inputs.npz'); ap.add_argument('--out', required=True)
    ap.add_argument('--no_ui', action='store_true'); ap.add_argument('--menu', default='models/menu.json'); ap.add_argument('--static', default=None)
    args = ap.parse_args(argv)

    try: open('/proc/sys/kernel/sched_autogroup_enabled', 'w').write('0')
    except Exception: pass
    T = args.T; t_start = time.monotonic() + 8.0
    base = os.path.splitext(args.out)[0]
    kids = []
    if args.scen != 'none':
        pid = os.fork()
        if pid == 0:
            try: rt.orchestrator(args.scen, args.seed, T + 1.0, t_start, base + '_bg.npy')
            finally: os._exit(0)
        kids.append(pid)
    if not args.no_ui:
        pid = os.fork()
        if pid == 0:
            try: rt.ui_loop(T + 0.5, t_start, base + '_ui.npy', seed=args.seed)
            finally: os._exit(0)
        kids.append(pid)

    import runtime as P
    menu = json.load(open(args.menu))
    names = menu['names']; runners, Ks = rt.load_menu(names)
    prof = pickle.load(open('prof/profile_stats.pkl', 'rb')) if os.path.exists('prof/profile_stats.pkl') else None
    info = dict(acc=np.array(menu['val_acc1']), tau0=np.array(menu['tau0']), lclass=np.array(menu['lclass']),
                D=args.D, alpha=args.alpha, budget=args.budget, rate=args.rate)
    if prof is not None: info.update(mu=prof['mu'], ratio_var=prof['ratio_var'])
    pol_name = args.policy
    if pol_name == 'random': pol = P.RandomPairs(info, seed=args.seed)
    elif pol_name == 'static':
        m, c = [int(v) for v in args.static.split(',')]; pol = P.Static(info, (m, c))
    elif pol_name in ('static_max', 'static_max_rt'):   # most accurate version whose *isolated* p99 meets D (naive deployment)
        p99i = np.array(menu['p99_iso']); okm = np.where(p99i <= args.D)[0]
        mm = int(okm[np.argmax(info['acc'][okm])]) if len(okm) else int(np.argmax(info['acc']))
        pol = P.Static(info, (mm, 0 if pol_name == 'static_max' else 2), pol_name)
    elif pol_name == 'static_prof':
        best, bp = -1.0, (int(np.argmin(info['tau0'])), 0)
        for (m_, c_), lat_ in prof['lat'].items():
            if np.mean(lat_ > args.D) <= args.alpha and rt.PRICE[c_] * args.rate <= args.budget and info['acc'][m_] > best:
                best, bp = info['acc'][m_], (m_, c_)
        pol = P.Static(info, bp, 'static_prof'); print('static_prof choice', names[bp[0]], rt.CFGS[bp[1]], flush=True)
    elif pol_name == 'reactive': pol = P.Reactive(info)
    elif pol_name == 'alert': pol = P.AlertLike(info)
    elif pol_name == 'crisp': pol = P.CRISP(info, prof['tables'])
    elif pol_name == 'crisp_notel': pol = P.CRISP(info, prof['tables'], use_tel=False, name='crisp_notel')
    elif pol_name == 'crisp_nocal': pol = P.CRISP(info, prof['tables'], use_calib=False, use_alpha=False, name='crisp_nocal')
    elif pol_name == 'crisp_noalpha': pol = P.CRISP(info, prof['tables'], use_alpha=False, name='crisp_noalpha')
    elif pol_name == 'crisp_nobudget': pol = P.CRISP(info, prof['tables'], use_budget=False, name='crisp_nobudget')
    else: raise ValueError(pol_name)

    Z = np.load(args.inputs); X64, U, Y = Z['X'], Z['U'], Z['Y']; N = len(Y)
    xs = [[np.ascontiguousarray(X64[i:i + 1, :, -K:]) for K in Ks] for i in range(min(N, 6000))]
    NX = len(xs)
    if time.monotonic() > t_start - 0.5: print('WARNING: setup overran start time', flush=True)
    # warm-up every model
    for j, r in enumerate(runners):
        for i in range(20): r(xs[i][j], U[i:i + 1])

    rng = np.random.RandomState(1000 + args.seed)
    arr = np.cumsum(rng.exponential(1.0 / args.rate, size=int(args.rate * T * 1.5) + 10))
    arr = arr[arr < T]; n = len(arr); off = int(rng.randint(N))
    F = {k: np.zeros(n) for k in ['wait', 'dec', 'inf', 'tot', 'rq', 'ps', 'pl', 'risk', 'alpha', 'lam', 'b']}
    I = {k: np.zeros(n, dtype=np.int16) for k in ['m', 'c', 'miss', 'skip', 'c1', 'h3']}
    tel = rt.Telemetry(); D = args.D
    rt.set_dispatch()
    dt = t_start - time.monotonic()
    if dt > 0: time.sleep(dt)
    for i in range(n):
        ta = t_start + arr[i]
        now = time.monotonic()
        if now < ta: time.sleep(ta - now)
        t0 = time.monotonic(); waited = (t0 - ta) * 1e3
        k = (off + i) % NX; kx = k
        if waited > D:
            F['wait'][i] = waited; F['tot'][i] = waited; I['miss'][i] = 1; I['skip'][i] = 1; I['m'][i] = -1; I['c'][i] = -1
            continue
        tl = tel.read()
        (m, c), extra = pol.select(tl, D - waited - 0.05)
        t1 = time.monotonic()
        rt.set_cfg(c)
        lg = runners[m](xs[kx][m], U[k:k + 1])
        t2 = time.monotonic()
        rt.set_dispatch()
        lg = lg[0].copy(); lg[0] = -1e9; top = np.argpartition(-lg, 3)[:3]; top = top[np.argsort(-lg[top])]
        inf = (t2 - t1) * 1e3; tot = (t2 - ta) * 1e3; miss = tot > D
        pol.update(m, c, inf, tl, t2, miss=miss)
        F['wait'][i] = waited; F['dec'][i] = (t1 - t0) * 1e3; F['inf'][i] = inf; F['tot'][i] = tot
        F['rq'][i], F['ps'][i], F['pl'][i] = tl
        F['risk'][i] = extra.get('risk', np.nan); F['alpha'][i] = extra.get('alpha_t', np.nan)
        F['lam'][i] = extra.get('lam', np.nan); F['b'][i] = extra.get('b', np.nan)
        I['m'][i] = m; I['c'][i] = c; I['miss'][i] = miss; I['c1'][i] = int(top[0] == Y[k]); I['h3'][i] = int(Y[k] in top)
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    for p in kids:
        try: os.waitpid(p, 0)
        except ChildProcessError: pass
    CPU = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    np.savez_compressed(args.out, t=arr, **F, **I, meta=json.dumps(dict(vars(args), cpu=CPU)), names=np.array(names))
    miss = I['miss'].mean(); acc_t = (I['c1'] * (1 - I['miss'])).mean()
    print(f"{pol.name:14s} {args.scen:9s} seed={args.seed} n={n} miss={miss*100:.2f}% timely_acc={acc_t*100:.2f}% "
          f"p95={np.percentile(F['tot'],95):.2f} p99={np.percentile(F['tot'],99):.2f}ms dec={F['dec'][I['skip']==0].mean()*1e3:.0f}us", flush=True)


def cmd_tables(argv):
    """Contention-conditioned tail tables and baseline statistics from the profiling runs."""
    import glob, json, pickle, math, numpy as np
    from runtime import TailTables, state_bins, H_WIN, H_THR
    menu = json.load(open('models/menu.json')); tau0 = np.array(menu['tau0']); lc = np.array(menu['lclass'])
    recs, lat = [], {}
    for f in sorted(glob.glob('prof/rand_*.npz')):
        Z = np.load(f); last = None
        for i in np.where(Z['skip'] == 0)[0]:
            m, c, inf = int(Z['m'][i]), int(Z['c'][i]), float(Z['inf'][i]); t_dec = Z['t'][i] + (Z['wait'][i] + Z['dec'][i]) / 1e3
            h = int(last is not None and t_dec - last[0] < H_WIN and last[1] > H_THR); rqb, psb = state_bins(int(Z['rq'][i]), float(Z['ps'][i]))
            recs.append((c, int(lc[m]), rqb, psb, h, math.log(max(inf, 1e-4) / tau0[m])))
            if c != 2: last = (t_dec + inf / 1e3, inf - tau0[m])
            lat.setdefault((m, c), []).append(inf)
    lat = {k: np.array(v) for k, v in lat.items()}; M = len(tau0); mu = np.ones((M, 3))
    for (m, c), v in lat.items(): mu[m, c] = v.mean()
    ratios = np.concatenate([v / mu[m, c] for (m, c), v in lat.items()])
    T = TailTables(recs)
    pickle.dump(dict(tables=T, mu=mu, ratio_var=float(np.var(ratios)), lat=lat, n=len(recs)), open('prof/profile_stats.pkl', 'wb'))
    print('records', len(recs), 'full cells', len(T.full), 'ratio_var', np.var(ratios))
    for (m, c), v in sorted(lat.items()):
        print(menu['names'][m], c, len(v), 'mean %.3f p95 %.3f p99 %.3f' % (v.mean(), np.percentile(v, 95), np.percentile(v, 99)))


def cmd_analyze(argv):
    """Aggregate live runs into results/*.json|csv and figs/*.png."""
    import glob, json, os, numpy as np
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from runtime import PRICE, CFGS, POOL
    os.makedirs('results', exist_ok=True); os.makedirs('figs', exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.labelsize': 7.5, 'legend.fontsize': 6.5,
                         'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'axes.linewidth': 0.6, 'savefig.dpi': 300})
    menu = json.load(open('models/menu.json')); cfg = json.load(open('models/exp_config.json')); names = menu['names']; M = len(names)
    LAB = {'crisp': 'CRISP (ours)', 'alert': 'ALERT-style', 'reactive': 'Reactive', 'static_prof': 'Static-Profiled',
           'static_max': 'Static-Max', 'static_max_rt': 'Static-Max-RT', 'crisp_notel': 'w/o telemetry',
           'crisp_nocal': 'w/o online calib.', 'crisp_noalpha': 'w/o miss-price control'}
    COL = {'crisp': '#c0392b', 'alert': '#2e86c1', 'reactive': '#27ae60', 'static_prof': '#8e44ad', 'static_max': '#7f8c8d',
           'static_max_rt': '#f39c12', 'crisp_notel': '#e59866', 'crisp_nocal': '#f5b7b1', 'crisp_noalpha': '#922b21'}
    SCEN = ['light', 'moderate', 'heavy', 'phase']
    def metrics(f):
        Z = np.load(f, allow_pickle=True); meta = json.loads(str(Z['meta'])); T = meta['T']
        miss = Z['miss'].astype(bool); sv = Z['skip'] == 0; c = Z['c']; m = Z['m']; inf = Z['inf']; tot = Z['tot']
        r = dict(n=int(len(miss)), miss=float(miss.mean()), tacc1=float((Z['c1'] * ~miss).mean()), thr3=float((Z['h3'] * ~miss).mean()),
                 acc1=float(Z['c1'][sv].mean()), p50=float(np.percentile(tot, 50)), p95=float(np.percentile(tot, 95)),
                 p99=float(np.percentile(tot, 99)), charge=float(PRICE[c[sv]].sum() / T), skip=float((~sv).mean()),
                 dec_med=float(np.median(Z['dec'][sv]) * 1e3), dec_p99=float(np.percentile(Z['dec'][sv], 99) * 1e3),
                 mshare=(np.bincount(m[sv], minlength=M) / sv.sum()).tolist(), cshare=(np.bincount(c[sv], minlength=3) / sv.sum()).tolist())
        uf = f.replace('.npz', '_ui.npy')
        if os.path.exists(uf):
            U = np.load(uf); r['jank'] = float((U[:, 1] > 1 / 60).mean()); r['ui_p99'] = float(np.percentile(U[:, 1], 99) * 1e3)
        return r
    def agg(files):
        R = [metrics(f) for f in files]; out = {'seeds': len(R)}
        for k in R[0]:
            if isinstance(R[0][k], list): out[k] = np.mean([r[k] for r in R], 0).tolist()
            else:
                v = [r[k] for r in R if k in r]; out[k] = float(np.mean(v)); out[k + '_sd'] = float(np.std(v))
        return out
    pols = ['crisp', 'alert', 'reactive', 'static_prof', 'static_max', 'static_max_rt', 'crisp_notel', 'crisp_nocal', 'crisp_noalpha']
    MAIN = {}
    for s in SCEN:
        for p in pols:
            fs = sorted(glob.glob(f'res/main_{p}_{s}_s*.npz'))
            if fs: MAIN.setdefault(s, {})[p] = agg(fs)
    json.dump(MAIN, open('results/main.json', 'w'), indent=1)
    with open('results/main_table.csv', 'w') as fh:
        fh.write('scenario,policy,seeds,timely_acc1,timely_hr3,miss_rate,p50_ms,p95_ms,p99_ms,priv_charge_ms_per_s,ui_jank,dec_med_us,served_acc1\n')
        for s in MAIN:
            for p, r in MAIN[s].items():
                fh.write(f"{s},{p},{r['seeds']},{r['tacc1']:.4f},{r['thr3']:.4f},{r['miss']:.4f},{r['p50']:.3f},{r['p95']:.3f},{r['p99']:.3f},"
                         f"{r['charge']:.2f},{r.get('jank', np.nan):.4f},{r['dec_med']:.1f},{r['acc1']:.4f}\n")
    OV = {p: {k: float(np.mean([MAIN[s][p][k] for s in MAIN if p in MAIN[s]])) for k in ['tacc1', 'thr3', 'miss', 'p95', 'p99', 'charge', 'jank', 'dec_med']}
          for p in pols if all(p in MAIN[s] for s in MAIN)}
    json.dump(OV, open('results/overall.json', 'w'), indent=1)
    SENS = {'D': {}, 'B': {}}
    for p in ['crisp', 'alert']:
        for Dv in cfg['D_list']:
            f = glob.glob(f'res/main_{p}_moderate_s1.npz') if Dv == cfg['D'] else glob.glob(f'res/sensD_{p}_{Dv}.npz')
            if f: SENS['D'].setdefault(p, {})[str(Dv)] = metrics(f[0])
    for p in ['crisp', 'alert']:
        for Bv in cfg['B_list']:
            f = glob.glob(f'res/main_{p}_moderate_s1.npz') if Bv == cfg['B'] else glob.glob(f'res/sensB_{p}_{Bv}.npz')
            if f: SENS['B'].setdefault(p, {})[str(Bv)] = metrics(f[0])
    json.dump(SENS, open('results/sensitivity.json', 'w'), indent=1)
    print(json.dumps({s: {p: {k: round(MAIN[s][p][k], 4) for k in ['tacc1', 'miss', 'p95', 'p99', 'charge', 'jank'] if k in MAIN[s][p]} for p in MAIN[s]} for s in MAIN}, indent=0))

    # ---------- Fig: motivation (profiled latency CDFs under training contention) ----------
    import pickle
    prof = pickle.load(open('prof/profile_stats.pkl', 'rb'))  # written by `experiment.py tables`
    top = int(np.argmax(menu['val_acc1']))
    neur = [i for i, n in enumerate(names) if n != 'markov']; small = min(neur, key=lambda i: menu['tau0'][i])
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    for (m, c, ls) in [(top, 0, '-'), (top, 1, '--'), (top, 2, ':'), (small, 0, '-.')]:
        v = np.sort(prof['lat'][(m, c)]); ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, lw=1.0, label=f'{names[m]} / {CFGS[c]}')
    ax.axvline(cfg['D'], color='k', lw=0.6); ax.text(cfg['D'] * 1.05, 0.05, f'D={cfg["D"]} ms', fontsize=6)
    ax.set_xscale('log'); ax.set_xlabel('inference latency under background contention (ms)'); ax.set_ylabel('CDF'); ax.legend(loc='lower right', frameon=False)
    ax.grid(alpha=0.3, lw=0.4); fig.tight_layout(pad=0.2); fig.savefig('figs/fig_motivation.png'); plt.close(fig)

    # ---------- Fig: main comparison ----------
    P6 = ['crisp', 'alert', 'reactive', 'static_prof', 'static_max', 'static_max_rt']; S = [s for s in SCEN if s in MAIN]
    fig, axs = plt.subplots(3, 1, figsize=(3.45, 3.9), sharex=True); w = 0.13; x = np.arange(len(S))
    for j, p in enumerate(P6):
        for a, k, sc in ((axs[0], 'tacc1', 100), (axs[1], 'miss', 100), (axs[2], 'p99', 1)):
            v = [MAIN[s][p][k] * sc if p in MAIN[s] else np.nan for s in S]; e = [MAIN[s][p].get(k + '_sd', 0) * sc if p in MAIN[s] else 0 for s in S]
            a.bar(x + (j - 2.5) * w, v, w, yerr=e if max(e) > 0 else None, color=COL[p], label=LAB[p], error_kw=dict(lw=0.4, capsize=1),
                  hatch='//' if p == 'static_max_rt' else None, ec='white' if p != 'static_max_rt' else '#333', lw=0.3)
    axs[0].set_ylabel('timely Acc@1 (%)'); axs[1].set_ylabel('deadline miss (%)'); axs[2].set_ylabel('p99 latency (ms)')
    axs[2].set_yscale('log'); axs[2].axhline(cfg['D'], color='k', lw=0.6, ls='--'); axs[1].axhline(2, color='k', lw=0.6, ls='--')
    axs[2].set_xticks(x); axs[2].set_xticklabels(S); axs[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=5.8)
    for a in axs: a.grid(axis='y', alpha=0.3, lw=0.4)
    lo = np.nanmin([MAIN[s][p]['tacc1'] * 100 for s in S for p in P6 if p in MAIN[s]]); axs[0].set_ylim(max(0, lo - 5), None)
    fig.tight_layout(pad=0.2, h_pad=0.3); fig.savefig('figs/fig_main.png'); plt.close(fig)

    # ---------- Fig: phase-shift time series ----------
    if os.path.exists('res/main_crisp_phase_s1.npz'):
        fig, axs = plt.subplots(3, 1, figsize=(3.45, 2.9), sharex=True)
        bg = np.load('res/main_crisp_phase_s1_bg.npy'); t = np.linspace(0, 45, 451); act = np.zeros(len(t)); st = {}
        for (tt, on, i) in bg:
            if on: st[int(i)] = tt
            else:
                s0 = st.pop(int(i), None)
                if s0 is not None: act += (t >= s0) & (t < tt)
        for i, s0 in st.items(): act += t >= s0
        axs[0].fill_between(t, act, step='mid', color='#bbb', lw=0); axs[0].set_ylabel('active bg\njobs')
        for p in ['crisp', 'alert', 'reactive', 'static_max']:
            f = f'res/main_{p}_phase_s1.npz'
            if not os.path.exists(f): continue
            Z = np.load(f); tt = Z['t']; ms = Z['miss'].astype(float); grid = np.arange(0, 45, 0.5)
            rm = [ms[(tt >= g - 1.5) & (tt < g + 1.5)].mean() * 100 if ((tt >= g - 1.5) & (tt < g + 1.5)).any() else np.nan for g in grid]
            axs[1].plot(grid, rm, color=COL[p], lw=0.9, label=LAB[p])
        axs[1].set_ylabel('miss rate (%)\n3-s window'); axs[1].legend(ncol=2, frameon=False, fontsize=5.6, loc='upper left')
        Z = np.load('res/main_crisp_phase_s1.npz'); sv = Z['skip'] == 0; order = np.argsort(np.argsort(menu['val_acc1']))
        for c, mk in zip(range(3), ['o', 's', '^']):
            sel = sv & (Z['c'] == c); axs[2].scatter(Z['t'][sel], order[Z['m'][sel]], s=1.2, marker=mk, label=CFGS[c])
        axs[2].set_yticks(range(M)); axs[2].set_yticklabels([names[i] for i in np.argsort(menu['val_acc1'])], fontsize=5)
        axs[2].legend(ncol=3, frameon=False, fontsize=5.6, loc='lower right', markerscale=3); axs[2].set_xlabel('time (s)'); axs[2].set_ylabel('CRISP choice')
        for a in axs: a.grid(alpha=0.3, lw=0.4)
        fig.tight_layout(pad=0.2, h_pad=0.2); fig.savefig('figs/fig_phase.png'); plt.close(fig)

    # ---------- Fig: risk-estimation quality ----------
    if os.path.exists('results/risk_eval.json'):
        RE = json.load(open('results/risk_eval.json')); est = ['CRISP', 'CRISP-noCal', 'CRISP-noTel', 'ALERT-style', 'Profiled-static']
        ec = ['#c0392b', '#f5b7b1', '#e59866', '#2e86c1', '#8e44ad']
        fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.65))
        for k, cc in zip(est, ec):
            if k in RE['reliability']:
                pr = np.array([a for a, b, n in RE['reliability'][k]]); ob = np.array([b for a, b, n in RE['reliability'][k]])
                axs[0].plot(pr, ob, 'o-', ms=2, lw=0.8, color=cc, label=k)
        axs[0].plot([1e-3, 1], [1e-3, 1], 'k:', lw=0.6); axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlim(3e-3, 1); axs[0].set_ylim(1e-3, 1)
        axs[0].set_xlabel('predicted risk'); axs[0].set_ylabel('observed miss freq.'); axs[0].legend(frameon=False, fontsize=4.8)
        Ds = list(RE['scores'].keys()); xx = np.arange(len(Ds)); ww = 0.15
        for j, (k, cc) in enumerate(zip(est, ec)):
            axs[1].bar(xx + (j - 2) * ww, [RE['scores'][d]['est_short'][k]['auc'] for d in Ds], ww, color=cc)
        axs[1].set_xticks(xx); axs[1].set_xticklabels([f'D={float(d):g} ms' for d in Ds]); axs[1].set_ylabel('AUC, short-job requests'); axs[1].set_ylim(0.25, 1.0)
        for a in axs: a.grid(alpha=0.3, lw=0.4)
        fig.tight_layout(pad=0.2); fig.savefig('figs/fig_risk.png'); plt.close(fig)

    # ---------- Fig: sensitivity ----------
    if SENS['D']:
        fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.45))
        for p, d in SENS['D'].items():
            ks = sorted(d, key=float); axs[0].plot([float(k) for k in ks], [d[k]['tacc1'] * 100 for k in ks], 'o-', ms=2, lw=0.8, color=COL[p], label=LAB[p])
            axs[1].plot([float(k) for k in ks], [d[k]['miss'] * 100 for k in ks], 'o-', ms=2, lw=0.8, color=COL[p])
        axs[0].set_xlabel('deadline D (ms)'); axs[0].set_ylabel('timely Acc@1 (%)'); axs[1].set_xlabel('deadline D (ms)'); axs[1].set_ylabel('miss (%)')
        for p, d in SENS['B'].items():
            ks = sorted(d, key=float); axs[2].plot([float(k) for k in ks], [d[k]['tacc1'] * 100 for k in ks], 'o-', ms=2, lw=0.8, color=COL[p])
        axs[2].set_xlabel('privilege budget B (tokens/s)'); axs[2].set_ylabel('timely Acc@1 (%)'); axs[0].legend(frameon=False, fontsize=4.6)
        for a in axs: a.grid(alpha=0.3, lw=0.4)
        fig.tight_layout(pad=0.15, w_pad=0.3); fig.savefig('figs/fig_sens.png'); plt.close(fig)
    print('figures done')

def cmd_reproduce(argv):
    """End-to-end reproduction (root, PSI). Approximate wall time on one 2.8 GHz core: ~2 h."""
    import tarfile, urllib.request
    py = sys.executable
    def sh(*a): print('+', ' '.join(a), flush=True); subprocess.run(list(a), check=True)
    open('/proc/sys/kernel/sched_autogroup_enabled', 'w').write('0')     # nice values must compete in one group
    for d in ('data', 'models', 'prof', 'res', 'results', 'figs'): os.makedirs(d, exist_ok=True)
    if not os.path.exists('data/lsapp.tsv'):                                # LSApp, Aliannejadi et al., ACM TOIS 2021
        urllib.request.urlretrieve('https://raw.githubusercontent.com/aliannejadi/LSApp/main/lsapp.tsv.gz', 'data/lsapp.tsv.gz')
        tarfile.open('data/lsapp.tsv.gz').extractall('data')
    sh(py, 'experiment.py', 'prep')
    for m in ('tf_xs', 'tf_s', 'gru_s', 'tf_m', 'tf_l'): sh(py, 'train.py', m)
    sh(py, 'experiment.py', 'post'); sh(py, 'experiment.py', 'menu')
    run = lambda *a: sh(py, 'experiment.py', 'run', *a)
    for i, s in enumerate(('light', 'moderate', 'heavy')):                 # profiling: random pairs, training seeds
        run('--policy', 'random', '--scen', s, '--seed', str(101 + i), '--T', '100', '--D', '200', '--rate', '40', '--inputs', 'data/val_inputs.npz', '--out', f'prof/rand_{s}.npz')
    sh(py, 'experiment.py', 'tables')
    for s in ('moderate', 'phase', 'heavy'):                               # Task A test traces (unseen seed)
        run('--policy', 'random', '--scen', s, '--seed', '1', '--T', '60', '--D', '200', '--rate', '40', '--out', f'res/randtest_{s}.npz')
    for s in ('moderate', 'phase', 'heavy', 'light'):                      # Task B live comparison
        for p in ('crisp', 'alert', 'reactive', 'static_prof', 'static_max', 'static_max_rt', 'crisp_notel', 'crisp_nocal', 'crisp_noalpha'):
            run('--policy', p, '--scen', s, '--seed', '1', '--T', '45', '--D', '5.0', '--alpha', '0.02', '--budget', '10.0', '--rate', '25', '--out', f'res/main_{p}_{s}_s1.npz')
    for D in ('2.0', '12.0'):                                              # sensitivity
        for p in ('crisp', 'alert'):
            run('--policy', p, '--scen', 'moderate', '--seed', '1', '--T', '45', '--D', D, '--alpha', '0.02', '--budget', '10.0', '--rate', '25', '--out', f'res/sensD_{p}_{D}.npz')
    for B in ('5.0', '20.0'):
        run('--policy', 'crisp', '--scen', 'moderate', '--seed', '1', '--T', '45', '--D', '5.0', '--alpha', '0.02', '--budget', B, '--rate', '25', '--out', f'res/sensB_crisp_{B}.npz')
    sh(py, '../contendbench.py', 'export', '.', 'traces')                  # -> ContendBench format, then score it
    sh(py, '../contendbench.py', 'evaluate', '--traces', 'traces'); sh(py, '../contendbench.py', 'live', '--traces', 'traces')
    sh(py, 'experiment.py', 'analyze')


COMMANDS = {k[4:]: v for k, v in dict(globals()).items() if k.startswith('cmd_')}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__); sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
