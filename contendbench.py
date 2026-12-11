"""ContendBench — real-device traces and a reference harness for timeout-risk estimation and
deadline-aware model / processor selection under CPU contention.

    python -m contendbench evaluate [--estimators ...] [--deadlines 2 5 12] [--json out.json]   # Task A
    python -m contendbench live     [--json out.json]                                          # Task B
    python -m contendbench check                                                               # reproduce published numbers
    python -m contendbench export <raw_run_dir> <traces_out_dir>                               # raw testbed logs -> traces

Only numpy and pandas are required."""
from __future__ import annotations
import argparse, glob, hashlib, json, math, os, sys, time
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

__version__ = "1.0.0"
CONFIGS = ("DEF", "BOOST", "RT")            # processor configurations (Linux scheduling classes)
TOKEN_PRICE = np.array([0.0, 1.0, 2.0])     # privileged tokens charged per dispatch
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.environ.get("CONTENDBENCH_TRACES", os.path.join(_HERE, "traces"))
RESULTS = os.path.join(_HERE, "results.json")

# =============================================================================================== data
@dataclass
class Menu:
    names: list
    tau0_ms: np.ndarray        # isolated median latency per model version
    val_acc1: np.ndarray
    test_acc1: np.ndarray
    test_hr3: np.ndarray

    @property
    def longest(self) -> int:
        return int(np.argmax(self.tau0_ms))


@dataclass
class Trace:
    name: str
    meta: dict
    df: pd.DataFrame = field(repr=False)
    _store: "TraceStore" = field(default=None, repr=False)

    def executed(self) -> pd.DataFrame:
        return self.df[self.df.skipped == 0]

    def sidecar(self, kind: str) -> pd.DataFrame | None:
        """kind = 'ui' (60 Hz foreground frames of this run) or 'bg' (background-job on/off events)."""
        t = self._store.table("ui_frames" if kind == "ui" else "bg_jobs")
        d = t[t.trace == self.name].drop(columns="trace")
        return d.reset_index(drop=True) if len(d) else None


class TraceStore:
    """All traces live in three files: requests.csv.gz, ui_frames.csv.gz, bg_jobs.csv.gz (+ traces.json)."""
    _cache: dict = {}

    def __init__(self, root: str | None = None):
        self.root = root or DEFAULT_ROOT
        self.index = json.load(open(os.path.join(self.root, "traces.json")))
        self._tables = {}

    @classmethod
    def get(cls, root=None):
        k = os.path.abspath(root or DEFAULT_ROOT)
        if k not in cls._cache:
            cls._cache[k] = TraceStore(k)
        return cls._cache[k]

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            self._tables[name] = pd.read_csv(os.path.join(self.root, name + ".csv.gz"))
        return self._tables[name]

    def traces(self, split: str, prefix: str = "") -> list[Trace]:
        req = self.table("requests"); out = []
        for meta in self.index["traces"]:
            if meta["split"] == split and meta["trace"].startswith(prefix):
                df = req[req.trace == meta["trace"]].drop(columns=["trace", "split"]).reset_index(drop=True)
                out.append(Trace(meta["trace"], meta, df, self))
        return out


def load_menu(root: str | None = None) -> Menu:
    m = TraceStore.get(root).index["menu"]
    return Menu(m["names"], np.array(m["tau0"]), np.array(m["val_acc1"]), np.array(m["test_acc1"]), np.array(m["test_hr3"]))


def load_split(split: str, root: str | None = None, prefix: str = "") -> list[Trace]:
    """split = 'profile' (training contention, for fitting), 'test' (unseen seeds) or 'live' (policy runs)."""
    return TraceStore.get(root).traces(split, prefix)

# ========================================================================================= metrics
EPS = 1e-4


def _clip(r):
    return np.clip(np.asarray(r, dtype=float), EPS, 1 - EPS)


def brier(r, y):
    return float(np.mean((_clip(r) - y) ** 2))


def logloss(r, y):
    r = _clip(r); return float(-np.mean(y * np.log(r) + (1 - y) * np.log(1 - r)))


def _midranks(x):
    order = np.argsort(x, kind="mergesort"); xs = x[order]; ranks = np.empty(len(x)); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0; i = j + 1
    return ranks


def auc(r, y):
    """ROC-AUC with tied scores counted as 1/2 (equals sklearn.metrics.roc_auc_score)."""
    r, y = _clip(r), np.asarray(y, dtype=bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((_midranks(r)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_ordinal(r, y):
    """Legacy variant of preprint v1 (ties broken by sequence order). Kept only for audit."""
    r, y = _clip(r), np.asarray(y, dtype=bool); o = np.argsort(r, kind="mergesort")
    rk = np.empty(len(r)); rk[o] = np.arange(1, len(r) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def ece(r, y, nb=10):
    """Expected calibration error with equal-mass bins."""
    r = _clip(r); q = np.quantile(r, np.linspace(0, 1, nb + 1))
    idx = np.clip(np.searchsorted(q, r, side="right") - 1, 0, nb - 1)
    return float(sum(abs(r[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(nb) if (idx == b).any()))


def reliability(r, y, edges=(0, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0), min_count=20):
    r = _clip(r); e = np.array(edges); b = np.clip(np.searchsorted(e, r, side="right") - 1, 0, len(e) - 2)
    return [(float(r[b == j].mean()), float(y[b == j].mean()), int((b == j).sum())) for j in range(len(e) - 1) if (b == j).sum() >= min_count]


def score(r, y):
    return dict(brier=brier(r, y), logloss=logloss(r, y), auc=auc(r, y), ece=ece(r, y), mean_pred=float(_clip(r).mean()))

# ====================================================================================== estimators
NC = 3
RQ_MAX = 5                               # run-queue bins 0..5+
PSI_EDGES = np.array([0.05, 0.3, 0.7])   # PSI(100 ms) bins
H_WIN_S, H_THR_MS = 0.5, 1.0             # persistence bit: last unprivileged request within 0.5 s was >1 ms late


def state_bins(runqueue, psi):
    return min(max(int(runqueue), 0), RQ_MAX), int(np.searchsorted(PSI_EDGES, psi, side="right"))


class Request:
    """What an estimator may see before execution."""
    __slots__ = ("t_decision_s", "model", "config", "runqueue", "psi_100ms", "psi_1s")

    def __init__(self, t, m, c, rq, ps, pl):
        self.t_decision_s, self.model, self.config, self.runqueue, self.psi_100ms, self.psi_1s = t, m, c, rq, ps, pl


class RiskEstimator:
    """Fitted once on the profiling split, then run prequentially on each test trace."""
    name = "base"

    def fit(self, profile, menu):
        self.menu = menu; return self

    def reset(self):
        """Called at the start of every test trace (online state must not leak across traces)."""

    def predict(self, req: Request, deadline_ms: float) -> float:
        raise NotImplementedError

    def update(self, req: Request, exec_ms: float, t_done_s: float, deadline_ms: float) -> None:
        """Observe the outcome of the request just predicted."""


def _profile_records(profile, menu):
    tau0 = menu.tau0_ms; recs, lat = [], {}
    for tr in profile:
        d = tr.executed(); last = None
        for m, c, ex, rq, ps, td in zip(d.model_idx.values, d.config_idx.values, d.exec_ms.values,
                                         d.runqueue.values, d.psi_100ms.values, d.t_decision_s.values):
            m, c = int(m), int(c)
            h = int(last is not None and td - last[0] < H_WIN_S and last[1] > H_THR_MS); q, s = state_bins(rq, ps)
            recs.append((c, m, q, s, h, math.log(max(ex, 1e-4) / tau0[m])))
            if c != NC - 1:
                last = (td + ex / 1e3, ex - tau0[m])
            lat.setdefault((m, c), []).append(ex)
    return recs, {k: np.array(v) for k, v in lat.items()}


class TailTables:
    """Contention-conditioned empirical log-slowdown distributions with hierarchical back-off."""

    def __init__(self, recs, nmin=60):
        self.nmin = nmin; stores = [{}, {}, {}, {}]
        for (c, l, q, s, h, z) in recs:
            for d, k in zip(stores, ((c, l, q, s, h), (c, l, q, h), (c, l, h), (c, l))):
                d.setdefault(k, []).append(z)
        self.full, self.l1, self.l2, self.coarse = ({k: np.sort(np.array(v)) for k, v in d.items()} for d in stores)

    def get(self, c, l, q, s, h, use_state=True):
        if use_state:
            for store, k in ((self.full, (c, l, q, s, h)), (self.l1, (c, l, q, h)), (self.l2, (c, l, h))):
                a = store.get(k)
                if a is not None and len(a) >= self.nmin:
                    return a
        return self.coarse[(c, l)]


class CRISPRisk(RiskEstimator):
    """CRISP: model-normalised log-slowdown, tail tables conditioned on run-queue, PSI and a persistence bit,
    re-centred online by a per-configuration conformal shift b_c."""
    name = "CRISP"

    def __init__(self, use_state=True, use_calib=True, alpha=0.02, eta_b=0.06, name=None):
        self.use_state, self.use_calib, self.alpha, self.eta_b = use_state, use_calib, alpha, eta_b
        if name:
            self.name = name

    def fit(self, profile, menu):
        super().fit(profile, menu); self.T = TailTables(_profile_records(profile, menu)[0]); return self

    def reset(self):
        self.b = np.zeros(NC); self.last = None; self._arr = None

    def predict(self, req, D):
        h = int(self.last is not None and req.t_decision_s - self.last[0] < H_WIN_S and self.last[1] > H_THR_MS)
        q, s = state_bins(req.runqueue, req.psi_100ms)
        arr = self.T.get(req.config, req.model, q, s, h, self.use_state); self._arr = arr
        th = math.log(max(D, 1e-3) / self.menu.tau0_ms[req.model]) - self.b[req.config]
        return (len(arr) - np.searchsorted(arr, th, side="right") + 0.5) / (len(arr) + 1.0)

    def update(self, req, exec_ms, t_done_s, D):
        m, c = req.model, req.config
        if self.use_calib:
            arr = self._arr; qhat = arr[min(len(arr) - 1, int(math.ceil((1 - self.alpha) * len(arr))) - 1)] + self.b[c]
            z = math.log(max(exec_ms, 1e-4) / self.menu.tau0_ms[m])
            self.b[c] = float(np.clip(self.b[c] + self.eta_b * ((z > qhat) - self.alpha), -1.5, 2.5))
        if c != NC - 1:
            self.last = (t_done_s, exec_ms - self.menu.tau0_ms[m])


class AlertStyle(RiskEstimator):
    """ALERT-style [Wan et al., USENIX ATC'20]: one global slowdown factor tracked by a Kalman filter over profiled
    per-pair mean latency, Gaussian deadline-meeting probability."""
    name = "ALERT-style"

    def fit(self, profile, menu):
        super().fit(profile, menu); _, lat = _profile_records(profile, menu); self.mu = np.ones((len(menu.names), NC))
        for (m, c), v in lat.items():
            self.mu[m, c] = v.mean()
        self.Rv = float(np.var(np.concatenate([v / self.mu[m, c] for (m, c), v in lat.items()]))); return self

    def reset(self):
        self.x, self.P, self.Q = 1.0, 0.1, 0.002

    def predict(self, req, D):
        z = (D / self.mu[req.model, req.config] - self.x) / math.sqrt(self.P + self.Rv)
        return 1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))

    def update(self, req, exec_ms, t_done_s, D):
        y = exec_ms / self.mu[req.model, req.config]; K = self.P / (self.P + self.Rv)
        self.x += K * (y - self.x); self.P = (1 - K) * self.P + self.Q


class ProfiledStatic(RiskEstimator):
    """Context-free profiled timeout rate of each (model, config) pair."""
    name = "Profiled-static"

    def fit(self, profile, menu):
        super().fit(profile, menu); _, self.lat = _profile_records(profile, menu); return self

    def predict(self, req, D):
        return float(np.mean(self.lat[(req.model, req.config)] > D))


class PairEWMA(RiskEstimator):
    """Online baseline: exponentially weighted timeout frequency per (model, config), initialised from profiling."""
    name = "Pair-EWMA"

    def __init__(self, beta=0.05):
        self.beta = beta

    def fit(self, profile, menu):
        super().fit(profile, menu); _, self.lat = _profile_records(profile, menu); return self

    def reset(self):
        self.p = {}

    def predict(self, req, D):
        k = (req.model, req.config)
        if k not in self.p:
            self.p[k] = float(np.mean(self.lat[k] > D))
        return self.p[k]

    def update(self, req, exec_ms, t_done_s, D):
        k = (req.model, req.config); self.p[k] = (1 - self.beta) * self.p[k] + self.beta * float(exec_ms > D)


REGISTRY = {
    "CRISP": lambda: CRISPRisk(),
    "CRISP-noCal": lambda: CRISPRisk(use_calib=False, name="CRISP-noCal"),
    "CRISP-noTel": lambda: CRISPRisk(use_state=False, name="CRISP-noTel"),
    "ALERT-style": lambda: AlertStyle(),
    "Profiled-static": lambda: ProfiledStatic(),
    "Pair-EWMA": lambda: PairEWMA(),
}


def make(name: str) -> RiskEstimator:
    return REGISTRY[name]()

# ================================================================ Task A: timeout-risk estimation
def evaluate(estimators=None, deadlines=(2.0, 5.0, 12.0), root=None, verbose=False):
    """Fit on 'profile', run prequentially over every 'test' trace (state reset per trace). Labels: exec_ms > D.
    'short' = requests of every version except the longest one (timeouts caused by scheduler waits)."""
    estimators = list(estimators or REGISTRY); menu = load_menu(root); prof = load_split("profile", root); tests = load_split("test", root)
    fitted = {k: make(k).fit(prof, menu) for k in estimators}; out = {}
    for D in deadlines:
        preds = {k: [] for k in estimators}; ys, ms, lat_s = [], [], {k: 0.0 for k in estimators}
        for tr in tests:
            d = tr.executed()
            for e in fitted.values():
                e.reset()
            for m, c, rq, ps, pl, td, ex, tdone in zip(d.model_idx.values, d.config_idx.values, d.runqueue.values, d.psi_100ms.values,
                                                        d.psi_1s.values, d.t_decision_s.values, d.exec_ms.values, d.t_done_s.values):
                req = Request(float(td), int(m), int(c), int(rq), float(ps), float(pl)); ys.append(ex > D); ms.append(int(m))
                for k, e in fitted.items():
                    t0 = time.perf_counter(); preds[k].append(e.predict(req, D)); lat_s[k] += time.perf_counter() - t0
                    e.update(req, float(ex), float(tdone), D)
        y = np.array(ys, dtype=float); short = np.array(ms) != menu.longest; n = len(y); P = {k: np.array(v) for k, v in preds.items()}
        out[str(D)] = dict(n=int(n), pos_rate=float(y.mean()), n_short=int(short.sum()), pos_short=float(y[short].mean()),
                           est={k: dict(score(v, y), predict_us=1e6 * lat_s[k] / n) for k, v in P.items()},
                           est_short={k: score(v[short], y[short]) for k, v in P.items()},
                           legacy_auc_ordinal={k: dict(all=auc_ordinal(v, y), short=auc_ordinal(v[short], y[short])) for k, v in P.items()},
                           reliability={k: reliability(v, y) for k, v in P.items()})
        if verbose:
            print(f"D = {D:g} ms done", file=sys.stderr)
    return out


def leaderboard_a(res, D):
    r = res[str(D)]; rows = sorted(r["est"], key=lambda k: -r["est_short"][k]["auc"])
    s = [f"Deadline D = {D:g} ms  |  {r['n']:,} requests ({100 * r['pos_rate']:.1f}% timeouts), {r['n_short']:,} short-job requests "
         f"({100 * r['pos_short']:.2f}% timeouts)", "",
         "| Estimator | AUC (short) | Brier (short) | AUC (all) | Brier (all) | LogLoss (all) | ECE (all) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in rows:
        a, b = r["est_short"][k], r["est"][k]
        s.append(f"| {k} | {a['auc']:.3f} | {a['brier']:.4f} | {b['auc']:.3f} | {b['brier']:.4f} | {b['logloss']:.4f} | {b['ece']:.4f} |")
    return "\n".join(s)

# ======================================================================== Task B: live selection
POLICIES = ["crisp", "alert", "reactive", "static_prof", "static_max", "static_max_rt", "crisp_notel", "crisp_nocal", "crisp_noalpha"]
LABEL = {"crisp": "CRISP", "alert": "ALERT-style", "reactive": "Reactive", "static_prof": "Static-Profiled", "static_max": "Static-Max",
         "static_max_rt": "Static-Max-RT (no budget)", "crisp_notel": "CRISP w/o telemetry", "crisp_nocal": "CRISP w/o online calibration",
         "crisp_noalpha": "CRISP w/o miss-price control"}
SCENARIOS = ["light", "moderate", "heavy", "phase"]


def run_metrics(tr):
    """timely Acc@1/HR@3 (late = wrong), miss, p50/p95/p99 end-to-end latency, privileged tokens/s, UI jank, decision overhead."""
    d = tr.df; sv = d.skipped.values == 0; miss = d.miss.values.astype(bool); T = tr.meta["duration_s"]
    r = dict(n=int(len(d)), timely_acc1=float((d.top1_correct.values * ~miss).mean()), timely_hr3=float((d.top3_hit.values * ~miss).mean()),
             miss=float(miss.mean()), p50=float(np.percentile(d.e2e_ms, 50)), p95=float(np.percentile(d.e2e_ms, 95)),
             p99=float(np.percentile(d.e2e_ms, 99)), tokens_per_s=float(TOKEN_PRICE[d.config_idx.values[sv]].sum() / T),
             decision_us=float(np.median(d.decision_ms.values[sv]) * 1e3),
             config_share={c: float((d.config.values[sv] == c).mean()) for c in CONFIGS})
    ui = tr.sidecar("ui")
    if ui is not None:
        r["jank"] = float((ui.frame_latency_s.values > 1 / 60).mean())
    return r


def live(root=None, prefix="main_"):
    out = {}
    for tr in load_split("live", root, prefix):
        p, s = tr.name[len("main_"):].rsplit("_", 1); out.setdefault(s, {})[p] = run_metrics(tr)
    return out


def leaderboard_b(res, scenarios=SCENARIOS, policies=POLICIES[:6]):
    s = ["| Policy | " + " | ".join(f"{x} miss" for x in scenarios) + " | avg miss | avg timely Acc@1 | avg p99 (ms) | avg tokens/s |",
         "|---|" + "---:|" * (len(scenarios) + 4)]
    for p in policies:
        v = [res[x][p] for x in scenarios]
        s.append(f"| {LABEL[p]} | " + " | ".join(f"{100 * r['miss']:.2f}%" for r in v) +
                 f" | **{100 * np.mean([r['miss'] for r in v]):.2f}%** | {100 * np.mean([r['timely_acc1'] for r in v]):.1f}% | "
                 f"{np.mean([r['p99'] for r in v]):.2f} | {np.mean([r['tokens_per_s'] for r in v]):.1f} |")
    return "\n".join(s)

# ================================================================================ reproduction check
def check(root=None):
    """Recompute every published number from the traces and compare with results.json."""
    ref = json.load(open(RESULTS)); ok = True

    def rep(name, worst, tol):
        nonlocal ok; good = worst <= tol; ok &= good; print(f"[{'PASS' if good else 'FAIL'}] {name:58s} max |diff| = {worst:.2e}")
    A = evaluate(root=root); RA = ref["task_a_risk_estimation"]
    rep("Task A metrics vs results.json (6 estimators x 3 deadlines)", max(abs(A[D][g][k][m] - RA[D][g][k][m]) for D in RA for g in ("est", "est_short")
        for k in RA[D][g] for m in ("brier", "logloss", "auc", "ece")), 1e-12)
    P1 = ref["preprint_v1"]["risk_eval"]["scores"]
    rep("Brier / log-loss / ECE vs preprint v1 Table II", max(abs(A[D][g][k][m] - P1[D][g][k][m]) for D in P1 for g in ("est", "est_short")
        for k in P1[D][g] for m in ("brier", "logloss", "ece")), 1e-12)
    rep("legacy ordinal AUC vs preprint v1 Table II", max(max(abs(A[D]["legacy_auc_ordinal"][k]["all"] - P1[D]["est"][k]["auc"]),
        abs(A[D]["legacy_auc_ordinal"][k]["short"] - P1[D]["est_short"][k]["auc"])) for D in P1 for k in P1[D]["est"]), 1e-12)
    B = live(root); PB = ref["paper"]["main"]
    keys = dict(tacc1="timely_acc1", thr3="timely_hr3", miss="miss", p50="p50", p95="p95", p99="p99", charge="tokens_per_s", jank="jank", dec_med="decision_us")
    rep("Task B live metrics vs paper Table III (9 policies x 4 regimes)", max(abs(PB[s][p][a] - B[s][p][b]) for s in PB for p in PB[s] for a, b in keys.items()), 1e-9)
    try:
        from sklearn.metrics import roc_auc_score
        rng = np.random.RandomState(0); r = rng.choice([1e-4, 0.01, 0.2, 0.5], 4000); y = rng.rand(4000) < r + 0.05
        rep("tie-aware AUC vs sklearn.metrics.roc_auc_score", abs(auc(r, y) - roc_auc_score(y, _clip(r))), 1e-12)
    except ImportError:
        print("[skip] scikit-learn not installed")
    return ok

# ============================================================================== raw logs -> traces
_POOL = [(t, n) for t in ("cpu", "burst", "mem") for n in (0, 0, 0, 10, 10)]


def export(raw_dir, out_dir):
    """Losslessly convert testbed logs (prof/rand_*.npz, res/randtest_*.npz, res/main_*_s1.npz, res/sens*.npz + _ui/_bg .npy)."""
    os.makedirs(out_dir, exist_ok=True); req, ui, bg, metas, menu = [], [], [], [], None
    jobs = [(f, "profile", os.path.basename(f)[:-4].replace("rand_", "profile_")) for f in sorted(glob.glob(f"{raw_dir}/prof/rand_*.npz"))]
    jobs += [(f, "test", os.path.basename(f)[:-4].replace("randtest_", "test_")) for f in sorted(glob.glob(f"{raw_dir}/res/randtest_*.npz"))]
    jobs += [(f, "live", os.path.basename(f)[:-4].replace("_s1", "")) for f in sorted(glob.glob(f"{raw_dir}/res/main_*_s1.npz")) + sorted(glob.glob(f"{raw_dir}/res/sens*.npz"))]
    for f, split, name in jobs:
        Z = np.load(f, allow_pickle=True); meta = json.loads(str(Z["meta"])); names = [str(x) for x in Z["names"]]
        m, c, sk = Z["m"].astype(int), Z["c"].astype(int), Z["skip"]; n = len(m); t_dec = Z["t"] + (Z["wait"] + Z["dec"]) / 1e3
        req.append(pd.DataFrame({
            "trace": name, "split": split, "req_id": np.arange(n), "t_arrival_s": Z["t"], "queue_wait_ms": Z["wait"], "decision_ms": Z["dec"],
            "t_decision_s": np.where(sk == 0, t_dec, np.nan), "exec_ms": np.where(sk == 0, Z["inf"], np.nan),
            "t_done_s": np.where(sk == 0, t_dec + Z["inf"] / 1e3, np.nan), "e2e_ms": Z["tot"],
            "model": [names[k] if k >= 0 else "" for k in m], "model_idx": m, "config": [CONFIGS[k] if k >= 0 else "" for k in c], "config_idx": c,
            "runqueue": Z["rq"].astype(int), "psi_100ms": Z["ps"], "psi_1s": Z["pl"], "skipped": sk.astype(int), "miss": Z["miss"].astype(int),
            "top1_correct": Z["c1"].astype(int), "top3_hit": Z["h3"].astype(int), "policy_risk": Z["risk"], "policy_miss_price": Z["alpha"],
            "policy_token_price": Z["lam"], "policy_calib_shift": Z["b"]}))
        for suf, cols, acc in (("_ui.npy", ["vsync_offset_s", "frame_latency_s", "cpu_work_s"], ui), ("_bg.npy", ["t_s", "active", "job_id"], bg)):
            g = f.replace(".npz", suf)
            if os.path.exists(g):
                d = pd.DataFrame(np.load(g).reshape(-1, len(cols)), columns=cols)
                if suf == "_bg.npy":
                    d["active"] = d["active"].astype(int); d["job_id"] = d["job_id"].astype(int)
                    d["job_type"] = [_POOL[j][0] for j in d.job_id]; d["job_nice"] = [_POOL[j][1] for j in d.job_id]
                d.insert(0, "trace", name); acc.append(d)
        metas.append(dict(trace=name, split=split, policy=meta["policy"], scenario=meta["scen"], seed=meta["seed"], duration_s=meta["T"],
                          deadline_ms=meta["D"], miss_target=meta["alpha"], token_budget_per_s=meta["budget"], arrival_rate_per_s=meta["rate"],
                          host_cpu=meta.get("cpu", "unknown"), n_requests=int(n), n_executed=int((sk == 0).sum())))
    files = {}
    for name, parts in (("requests", req), ("ui_frames", ui), ("bg_jobs", bg)):
        p = os.path.join(out_dir, name + ".csv.gz"); pd.concat(parts, ignore_index=True).to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        files[name + ".csv.gz"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    mf = os.path.join(raw_dir, "models", "menu.json")
    if os.path.exists(mf):
        menu = json.load(open(mf))
    json.dump(dict(version=__version__, files_sha256=files, menu=menu, traces=metas), open(os.path.join(out_dir, "traces.json"), "w"), indent=1)
    print(f"{len(metas)} traces, {sum(x['n_requests'] for x in metas):,} requests -> {out_dir}")

# =============================================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="contendbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("evaluate", help="Task A leaderboard"); a.add_argument("--estimators", nargs="+", default=list(REGISTRY))
    a.add_argument("--deadlines", nargs="+", type=float, default=[2.0, 5.0, 12.0]); a.add_argument("--traces"); a.add_argument("--json")
    b = sp.add_parser("live", help="Task B leaderboard"); b.add_argument("--traces"); b.add_argument("--json")
    c = sp.add_parser("check", help="verify published numbers"); c.add_argument("--traces")
    e = sp.add_parser("export", help="raw testbed logs -> traces"); e.add_argument("raw_dir"); e.add_argument("out_dir")
    x = ap.parse_args(argv)
    if x.cmd == "evaluate":
        res = evaluate(x.estimators, x.deadlines, x.traces)
        for D in x.deadlines:
            print(leaderboard_a(res, D)); print()
        if x.json:
            json.dump(res, open(x.json, "w"), indent=1)
    elif x.cmd == "live":
        res = live(x.traces); print(leaderboard_b(res)); print()
        print(leaderboard_b(res, policies=["crisp", "crisp_notel", "crisp_nocal", "crisp_noalpha"]))
        if x.json:
            json.dump(res, open(x.json, "w"), indent=1)
    elif x.cmd == "check":
        sys.exit(0 if check(x.traces) else 1)
    elif x.cmd == "export":
        export(x.raw_dir, x.out_dir)


if __name__ == "__main__":
    main()
