"""CRISP runtime: processor configurations, scheduler telemetry, contention testbed (background jobs, 60 Hz UI loop),
model menu, and selection policies (CRISP and baselines).
Runtime testbed for deadline-aware (model, processor-configuration) selection on a real device.
Processor configurations follow Android thread-priority classes:
  DEF   : SCHED_OTHER, nice 0   (unprivileged fair share)
  BOOST : SCHED_OTHER, nice -8  (THREAD_PRIORITY_URGENT_DISPLAY, privileged)
  RT    : SCHED_FIFO prio 5     (real-time, privileged; preempts all CFS work incl. UI)
"""
import os, time, json, signal, math, numpy as np

CFGS = ['DEF', 'BOOST', 'RT']
NICE = {'DEF': 0, 'BOOST': -8}
PRICE = np.array([0.0, 1.0, 2.0])          # privilege charge per ms of execution
PRIO_DISPATCH, PRIO_INFER_RT, PRIO_ORCH = 20, 5, 30
UI_NICE = -10

def set_dispatch():
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(PRIO_DISPATCH))

def set_cfg(c):
    name = CFGS[c]
    if name == 'RT':
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(PRIO_INFER_RT))
    else:
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.setpriority(os.PRIO_PROCESS, 0, NICE[name])

# ---------------- telemetry ----------------
class Telemetry:
    """Cheap scheduler telemetry: run-queue length (/proc/stat) and PSI cpu 'some' stall rate."""
    def __init__(self):
        self.hist = []   # (t, psi_total_us)
    def read(self):
        t = time.monotonic()
        with open('/proc/loadavg', 'rb') as f:          # 4th field: runnable/total tasks
            rq = int(f.read().split()[3].split(b'/')[0]) - 1
        with open('/proc/pressure/cpu', 'rb') as f:
            tot = int(f.readline().rsplit(b'total=', 1)[1])
        self.hist.append((t, tot))
        if len(self.hist) > 400: self.hist = self.hist[-200:]
        return rq, self._rate(t, tot, 0.1), self._rate(t, tot, 1.0)
    def _rate(self, t, tot, win):
        # PSI stall fraction over the most recent window of ~win seconds
        for (t0, v0) in reversed(self.hist[:-1]):
            if t - t0 >= win: break
        else:
            if len(self.hist) < 2: return 0.0
            t0, v0 = self.hist[0]
        dt = t - t0
        return min(1.0, max(0.0, (tot - v0) / 1e6 / dt)) if dt > 1e-4 else 0.0

# ---------------- background contention ----------------
STRESS_TYPES = ['cpu', 'burst', 'mem']
SCEN = {  # arrival rate (jobs/s), mean duration (s), type probabilities (cpu, burst, mem)
    'light':    dict(lam=0.25, dur=2.0, p=(0.5, 0.4, 0.1)),
    'moderate': dict(lam=0.6,  dur=3.0, p=(0.45, 0.3, 0.25)),
    'heavy':    dict(lam=1.2,  dur=4.0, p=(0.4, 0.2, 0.4)),
    'phase':    dict(lam=None, dur=3.0, p=(0.45, 0.25, 0.3)),
}
POOL = [(t, n) for t in STRESS_TYPES for n in (0, 0, 0, 10, 10)]   # (type, nice): 15 background tasks

def make_schedule(kind, seed, T):
    rng = np.random.RandomState(seed); sc = SCEN[kind]; jobs = []; t = 0.0
    while t < T:
        if kind == 'phase':
            lam = 2.0 if int(t // 12) % 2 == 1 else 0.05
        else:
            lam = sc['lam']
        t += rng.exponential(1.0 / lam)
        if t >= T: break
        d = min(rng.exponential(sc['dur']) + 0.2, 15.0)
        typ = rng.choice(3, p=sc['p']); nice = 0 if rng.rand() < 0.6 else 10
        jobs.append((t, min(t + d, T), STRESS_TYPES[typ], nice))
    # assign to pool processes; drop job if no free process of that (type,nice)
    busy = {i: 0.0 for i in range(len(POOL))}; ev = []
    for (s, e, typ, nice) in jobs:
        cands = [i for i, (pt, pn) in enumerate(POOL) if pt == typ and pn == nice and busy[i] <= s]
        if not cands: continue
        i = cands[0]; busy[i] = e; ev.append((s, 1, i)); ev.append((e, 0, i))
    ev.sort()
    return ev

def _stressor(typ, nice):
    os.setpriority(os.PRIO_PROCESS, 0, nice)
    os.kill(os.getpid(), signal.SIGSTOP)
    rng = np.random.RandomState(os.getpid())
    if typ == 'cpu':
        x = 0
        while True:
            for i in range(20000): x += i * i
            x &= 0xFFFF
    elif typ == 'mem':
        a = np.ones(12_000_000); b = np.empty_like(a)   # 2 x 96 MB streaming working set
        while True:
            np.add(a, 1.0, out=b); np.multiply(b, 0.5, out=a)
    else:  # periodic bursty task (sync / sensor / media style)
        while True:
            on = rng.uniform(0.002, 0.010); off = rng.uniform(0.005, 0.020)
            t0 = time.thread_time()
            while time.thread_time() - t0 < on: pass
            time.sleep(off)

def orchestrator(kind, seed, T, t_start, logpath):
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(PRIO_ORCH))
    ev = make_schedule(kind, seed, T)
    pids = []
    for (typ, nice) in POOL:
        pid = os.fork()
        if pid == 0:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            try: _stressor(typ, nice)
            finally: os._exit(0)
        pids.append(pid)
    time.sleep(0.5)
    for p in pids:  # make sure all are stopped
        try: os.kill(p, signal.SIGSTOP)
        except ProcessLookupError: pass
    log = []
    for (t, on, i) in ev:
        dt = t_start + t - time.monotonic()
        if dt > 0: time.sleep(dt)
        os.kill(pids[i], signal.SIGCONT if on else signal.SIGSTOP)
        log.append((time.monotonic() - t_start, on, i))
    dt = t_start + T - time.monotonic()
    if dt > 0: time.sleep(dt)
    for p in pids:
        try: os.kill(p, signal.SIGKILL)
        except ProcessLookupError: pass
    for p in pids:
        try: os.waitpid(p, 0)
        except ChildProcessError: pass
    np.save(logpath, np.array(log, dtype=np.float64).reshape(-1, 3))

# ---------------- foreground UI load ----------------
def ui_loop(T, t_start, logpath, seed=7):
    """60 Hz foreground render loop at nice -10; each frame consumes ~2.5 ms of CPU time."""
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.setpriority(os.PRIO_PROCESS, 0, UI_NICE)
    rng = np.random.RandomState(seed); P = 1 / 60.0
    frames = []; k = 0
    dt = t_start - time.monotonic()
    if dt > 0: time.sleep(dt)
    while True:
        tv = t_start + k * P
        if tv > t_start + T: break
        now = time.monotonic()
        if now < tv: time.sleep(tv - now)
        w = float(np.clip(rng.lognormal(math.log(0.0025), 0.35), 0.001, 0.008))
        c0 = time.thread_time()
        while time.thread_time() - c0 < w: pass
        done = time.monotonic()
        frames.append((tv - t_start, done - tv, w))
        k = max(k + 1, int(math.ceil((done - t_start) / P)))   # skip vsyncs already passed
    np.save(logpath, np.array(frames))

# ---------------- model menu ----------------
class Markov:
    """Personalised first-order transition model with global back-off (lookup table)."""
    def __init__(self, path):
        z = np.load(path); self.Tu = z['Tu']; self.Tg = z['Tg']
    def run(self, x, u):
        a = int(x[0, 0, -1]); row = self.Tu[int(u[0]), a] + 0.05 * self.Tg[a]
        return row[None, :]

ENSEMBLES = {'ens5': ['tf_l_fp32', 'tf_m_fp32', 'tf_s_fp32', 'gru_s_fp32', 'tf_xs_fp32'],
             'ens3': ['tf_l_fp32', 'tf_s_fp32', 'gru_s_fp32']}

def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

def load_menu(menu_names, model_dir='models'):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    runners, Ks = [], []
    for n in menu_names:
        if n == 'markov':
            mk = Markov(f'{model_dir}/markov.npz'); runners.append(mk.run); Ks.append(1); continue
        if n in ENSEMBLES:   # ensemble model version: average of component probabilities
            comps = [ort.InferenceSession(f'{model_dir}/{c}.onnx', so, providers=['CPUExecutionProvider']) for c in ENSEMBLES[n]]
            cks = [c.get_inputs()[0].shape[2] for c in comps]
            def run_ens(x, u, comps=comps, cks=cks):
                p = sum(_softmax(c.run(None, {'x': np.ascontiguousarray(x[:, :, -k:]), 'u': u})[0]) for c, k in zip(comps, cks))
                return np.log(p / len(comps) + 1e-12)
            runners.append(run_ens); Ks.append(max(cks)); continue
        s = ort.InferenceSession(f'{model_dir}/{n}.onnx', so, providers=['CPUExecutionProvider'])
        K = s.get_inputs()[0].shape[2]
        runners.append(lambda x, u, s=s: s.run(None, {'x': x, 'u': u})[0]); Ks.append(K)
    return runners, Ks


# ====================================================================================================
# Selection policies for joint (model variant, processor configuration) choice. All latencies in milliseconds.

import math, time

NC = 3
RQ_EDGES = 5                       # run-queue bins 0..5+
PS_EDGES = np.array([0.05, 0.3, 0.7])  # PSI(100ms) bins

def state_bins(rq, ps):
    return min(max(rq, 0), RQ_EDGES), int(np.searchsorted(PS_EDGES, ps, side='right'))

class TailTables:
    """Contention-conditioned empirical distributions of log-slowdown z=log(L/tau0), keyed by
    (config, version, run-queue bin, PSI bin, persistence bit) with hierarchical back-off."""
    def __init__(self, recs, nmin=60):
        self.nmin = nmin; self.full, self.l1, self.l2, self.coarse = {}, {}, {}, {}
        tmp = [{}, {}, {}, {}]
        for (c, l, q, s, h, z) in recs:
            for d, k in zip(tmp, ((c, l, q, s, h), (c, l, q, h), (c, l, h), (c, l))): d.setdefault(k, []).append(z)
        for d, store in zip(tmp, (self.full, self.l1, self.l2, self.coarse)):
            for k, v in d.items(): store[k] = np.sort(np.array(v))
    def get(self, c, l, q, s, h, use_tel=True):
        if use_tel:
            for store, k in ((self.full, (c, l, q, s, h)), (self.l1, (c, l, q, h)), (self.l2, (c, l, h))):
                a = store.get(k)
                if a is not None and len(a) >= self.nmin: return a
        return self.coarse[(c, l)]

H_WIN, H_THR = 0.5, 1.0      # persistence: last unprivileged request within 0.5 s delayed by > 1 ms

class Base:
    name = 'base'
    def __init__(self, info): self.info = info; self.M = len(info['acc'])
    def update(self, m, c, L, tel, now, miss=None): pass
    def charge(self, c, exec_ms): return PRICE[c]          # privileged-dispatch tokens per request

class Static(Base):
    def __init__(self, info, pair, name='static'): super().__init__(info); self.pair = pair; self.name = name
    def select(self, tel, slack): return self.pair, {}

class RandomPairs(Base):
    name = 'random'
    def __init__(self, info, seed=0): super().__init__(info); self.rng = np.random.RandomState(seed)
    def select(self, tel, slack): return (int(self.rng.randint(self.M)), int(self.rng.randint(NC))), {}

class Reactive(Base):
    """Feedback ladder: escalate processor class on a miss (token bucket budget), else downgrade model;
    after a run of comfortable hits, de-escalate / upgrade."""
    name = 'reactive'
    def __init__(self, info):
        super().__init__(info); self.order = list(np.argsort(-info['acc'])); self.i = 0; self.c = 0
        self.ok = 0; self.tokens = info['budget']; self.last = None
    def select(self, tel, slack):
        m = self.order[self.i]
        need = PRICE[self.c]
        c = self.c if self.tokens >= need else 0
        return (m, c), {}
    def update(self, m, c, L, tel, now, miss=None):
        D = self.info['D']; B = self.info['budget']; miss = (L > D) if miss is None else miss
        if self.last is not None: self.tokens = min(B, self.tokens + B * (now - self.last))
        self.last = now; self.tokens -= self.charge(c, L)
        if miss:
            self.ok = 0
            if self.c < NC - 1 and self.tokens > 0: self.c += 1
            else: self.i = min(self.i + 2, self.M - 1)
        elif L < 0.5 * D:
            self.ok += 1
            if self.ok >= 30:
                self.ok = 0
                if self.c > 0: self.c -= 1
                elif self.i > 0: self.i -= 1
        else: self.ok = 0

class DualPrice:
    """Online Lagrangian price for the privileged-execution budget (ms of privileged charge per second)."""
    def __init__(self, info, eta=1e-3): self.lam = 0.0; self.eta = eta; self.per_req = info['budget'] / info['rate']
    def step(self, charge): self.lam = max(0.0, self.lam + self.eta * (charge - self.per_req))

class AlertLike(Base):
    """ALERT-style: global slowdown factor tracked by a Kalman filter, Gaussian deadline-meeting probability."""
    name = 'alert'
    def __init__(self, info, use_budget=True):
        super().__init__(info); self.mu = info['mu']; self.x = 1.0; self.P = 0.1
        self.R = info['ratio_var']; self.Q = 0.002; self.dual = DualPrice(info); self.use_budget = use_budget
    def select(self, tel, slack):
        a = self.info['acc']; alpha = self.info['alpha']
        sd = math.sqrt(self.P + self.R)
        z = (slack / self.mu - self.x) / (sd + 1e-9)
        pok = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
        U = a[:, None] * pok - (self.dual.lam if self.use_budget else 0) * PRICE[None, :]
        feas = pok >= 1 - alpha
        if feas.any(): U = np.where(feas, U, -1e9); m, c = np.unravel_index(np.argmax(U), U.shape)
        else: m, c = np.unravel_index(np.argmax(pok - 1e-3 * PRICE[None, :]), pok.shape)
        return (int(m), int(c)), {'risk': float(1 - pok[m, c])}
    def update(self, m, c, L, tel, now, miss=None):
        y = L / self.mu[m, c]; K = self.P / (self.P + self.R)
        self.x += K * (y - self.x); self.P = (1 - K) * self.P + self.Q
        self.dual.step(self.charge(c, L))

class CRISP(Base):
    """Calibrated Risk-aware Selection of model-Processor pairs (ours).
    risk(m,c) = P[ z > log(D_eff/tau0_m) - b_c | config c, length class l_m, contention state s ]
    - b_c  : per-configuration online conformal shift (quantile tracking at level 1-alpha*)
    - mu_t : miss price, closed-loop multiplicative update holding the long-run miss rate at alpha*
    - lambda_t : dual price of privileged tokens (budget B per second)
    """
    name = 'crisp'
    def __init__(self, info, tables, use_tel=True, use_calib=True, use_alpha=True, use_budget=True,
                 eta_b=0.06, gamma=0.012, mu0=1.0, rcap=0.5, name=None):
        super().__init__(info); self.T = tables; self.use_tel = use_tel; self.use_calib = use_calib
        self.use_alpha = use_alpha; self.use_budget = use_budget; self.eta_b = eta_b; self.gamma = gamma
        self.a_star = info['alpha']; self.mu_t = mu0; self.rcap = rcap; self.b = np.zeros(NC); self.dual = DualPrice(info)
        self.lc = info['lclass']; self.tau0 = info['tau0']; self.acc = info['acc']
        self.by_class = {l: np.where(self.lc == l)[0] for l in sorted(set(int(v) for v in self.lc))}
        self.cache = {}; self.ctx = None; self.last_def = None
        if name: self.name = name
    def risk(self, tel, Deff, now=None):
        now = time.monotonic() if now is None else now
        h = int(self.last_def is not None and now - self.last_def[0] < H_WIN and self.last_def[1] > H_THR)
        rqb, psb = state_bins(tel[0], tel[1]); key = (rqb, psb, h) if self.use_tel else None
        arrs = self.cache.get(key)
        if arrs is None:
            arrs = {(c, l): self.T.get(c, l, rqb, psb, h, self.use_tel) for c in range(NC) for l in self.by_class}; self.cache[key] = arrs
        lt = np.log(max(Deff, 1e-3) / self.tau0); R = np.ones((self.M, NC))
        for (c, l), arr in arrs.items():
            mods = self.by_class[l]; k = np.searchsorted(arr, lt[mods] - self.b[c], side='right')
            R[mods, c] = (len(arr) - k + 0.5) / (len(arr) + 1.0)
        return R, arrs, (rqb, psb, h)
    def select(self, tel, slack):
        R, arrs, st = self.risk(tel, slack)
        lam = self.dual.lam if self.use_budget else 0.0
        U = self.acc[:, None] * (1 - R) - self.mu_t * R - lam * PRICE[None, :]
        U = np.where(R <= self.rcap, U, -1e9); m, c = np.unravel_index(np.argmax(U), U.shape)
        if U[m, c] <= -1e8: m, c = np.unravel_index(np.argmin(R + 1e-4 * PRICE[None, :]), R.shape)
        m, c = int(m), int(c); self.ctx = (arrs[(c, int(self.lc[m]))], st)
        return (m, c), {'risk': float(R[m, c]), 'alpha_t': self.mu_t, 'lam': lam, 'b': float(self.b[c])}
    def update(self, m, c, L, tel, now, miss=None):
        miss = (L > self.info['D']) if miss is None else miss
        if self.use_calib and self.ctx is not None:
            arr = self.ctx[0]; q = arr[min(len(arr) - 1, int(math.ceil((1 - self.a_star) * len(arr))) - 1)] + self.b[c]
            z = math.log(max(L, 1e-4) / self.tau0[m])
            self.b[c] = float(np.clip(self.b[c] + self.eta_b * ((z > q) - self.a_star), -1.5, 2.5))
        if c != NC - 1: self.last_def = (now, L - self.tau0[m])
        if self.use_alpha:
            lm = math.log(self.mu_t) + self.gamma * (float(miss) - self.a_star) / self.a_star
            self.mu_t = float(np.clip(math.exp(lm), 0.05, 50.0))
        self.dual.step(self.charge(c, L))
