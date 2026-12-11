<div align="center">

# CRISP · ContendBench

### Deadline-aware model & processor selection for on-device intent prediction<br/>— a runtime, 69,128 real-device inference requests, and a reproducible benchmark

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](#-quick-start)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.24-005CED?logo=onnx&logoColor=white)](testbed/runtime.py)
[![Linux PSI](https://img.shields.io/badge/Linux-EEVDF%20%C2%B7%20PSI-FCC624?logo=linux&logoColor=black)](#-contendbench)
[![Traces](https://img.shields.io/badge/real--device%20requests-69%2C128-8A2BE2)](#trace-datasheet)
[![Reproduced](https://img.shields.io/badge/paper%20numbers-recomputed%20from%20traces-2EA44F)](#-quick-start)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](#%EF%B8%8F-license)

**Wenbin Shang**<sup>1,✉</sup> · **Tingjie Chen**<sup>2</sup><br/>
<sup>1</sup>University of Glasgow &nbsp;·&nbsp; <sup>2</sup>Intel, Shanghai<br/>
<sub>✉ shang.wenbin@ieee.org</sub>

[**Paper**](#-paper) · [**Benchmark**](#-contendbench) · [**Quick start**](#-quick-start) · [**Method**](#-crisp-in-one-page) · [**Results**](#-results) · [**Traces**](#trace-datasheet) · [**Reproduce**](#-reproducing-the-paper) · [**Cite**](#-citation)

<img src="docs/crisp_overview.svg" width="900" alt="CRISP runtime: timeout-risk estimator, priced selector, execution and online adjustment"/>

</div>

> **TL;DR.** An on-device predictor that must answer within a few milliseconds shares the CPU with the UI and with background jobs. Under that contention, even a 150-µs model misses a 5-ms deadline in about 4 % of its default-priority runs, and the misses come from *scheduler waits*, not from computation. **CRISP** chooses, per request, *which compressed model version to run* and *which processor configuration it may use*, from a calibrated estimate of timeout risk. **ContendBench** releases the real-device traces behind the paper (per-request latency aligned with scheduler telemetry, foreground frames and background-job schedules) together with a harness that scores any timeout-risk estimator or selection policy, and that recomputes every number in the paper from the raw traces.

<table>
<tr>
<td width="25%" align="center"><h2>1.72 %</h2><sub>average deadline-miss rate of CRISP across four contention regimes<br/>(target 2 %; Static-Max 4.03 %, ALERT-style 2.43 %)</sub></td>
<td width="25%" align="center"><h2>0.874</h2><sub>AUC for predicting short-job timeouts at D = 5 ms<br/>(ALERT-style 0.745, profiled rate 0.711)</sub></td>
<td width="25%" align="center"><h2>1.34 %</h2><sub>miss rate in the never-profiled <i>phase</i> regime<br/>(ALERT-style 3.19 %; p99 5.2 vs 8.0 ms)</sub></td>
<td width="25%" align="center"><h2>69,128</h2><sub>real-device requests in 48 traces, with 125,288 foreground frames and 2,336 background-job events</sub></td>
</tr>
</table>

---

## Contents

1. [Why this problem matters](#-why-this-problem-matters)
2. [What is in this repository](#-what-is-in-this-repository)
3. [ContendBench](#-contendbench) — tasks, data, protocol, leaderboards
4. [Quick start](#-quick-start) — score an estimator in seconds, no special hardware
5. [CRISP in one page](#-crisp-in-one-page) — formulation, estimator, online control
6. [Results](#-results) — contention, live comparison, regime shifts, sensitivity
7. [Reproducing the paper](#-reproducing-the-paper) — end-to-end on a Linux host
8. [Measurement conditions](#-measurement-conditions)
9. [Paper](#-paper) · [Citation](#-citation) · [License](#-license) · [Acknowledgements](#-acknowledgements) · [Changelog](#-changelog)

---

## 🎯 Why this problem matters

Mobile and embedded systems increasingly run predictive models *on the device*: which app the user will open next (to pre-launch it), which shortcut to surface, when to wake an assistant. Keeping inference local protects privacy and removes the network from the critical path, but it places the model in direct competition with foreground rendering and background work for the same processor. A prediction that arrives after the launcher has drawn its first frame is worthless.

Two observations from our measurements drive this work:

* **Latency under contention is heavy-tailed, and the tail belongs to the scheduler.** In the profiling traces, the 150-µs TF-S-INT8 model exceeds 5 ms in **4.3 %** of its default-priority runs (p99 **11.2 ms**), and even a 2.4-µs table lookup exceeds 5 ms in **3.5 %** of runs. Raising the fair-share weight does not help (BOOST p99 **10.9 ms**); only real-time dispatch removes the wait (RT p99 **1.14 ms**).
* **Model choice and processor configuration interact.** Privileged configurations are a shared, rationed resource, while smaller models are only a partial remedy against waits that do not depend on model size. A runtime must decide both jointly, per request, from the *probability* of a timeout, not from mean latency.

Public latency datasets typically report the isolated latency of each model. Evaluating runtime policies for this setting requires something different: **per-request latency recorded together with the scheduler state at dispatch, the processor configuration used, the concurrent foreground frames and the background-job schedule.** ContendBench provides exactly that, so new estimators and policies can be compared offline, in seconds, on identical conditions.

---

## 📦 What is in this repository

```text
crisp-contendbench/
├── contendbench.py        # the benchmark in one file (numpy + pandas): trace loader, RiskEstimator API,
│                          #   6 reference estimators, metrics, Task A / Task B leaderboards, `check`, `export`
├── results.json           # every number of the paper and of both leaderboards
├── traces/                # 48 real-device traces (CC BY 4.0)
│   ├── requests.csv.gz    #   69,128 requests, one row each; column `trace` identifies the run
│   ├── ui_frames.csv.gz   #   125,288 foreground frames (60 Hz render loop)
│   ├── bg_jobs.csv.gz     #   2,336 background-job on/off events
│   └── traces.json        #   per-trace metadata, model menu, SHA-256 of the data files
├── testbed/               # the live system used in the paper (Linux, root)
│   ├── runtime.py         #   processor configurations, PSI telemetry, contention generator, 60 Hz UI loop,
│   │                      #   model menu, CRISP and all baseline policies
│   ├── experiment.py      #   prep · post · menu · run · tables · analyze · reproduce
│   └── train.py           #   LSApp next-app models (PyTorch) → ONNX
├── docs/                  # figures of this README
├── pyproject.toml · CITATION.cff · LICENSE
└── .github/workflows/     # CI: `python -m contendbench check`
```

---

## 🧪 ContendBench

### Two tasks

| | **Task A — Timeout-risk estimation** | **Task B — Deadline-aware selection** |
|---|---|---|
| Question | Before a request runs, how likely is it that the chosen (model, configuration) pair exceeds the deadline *D*? | Which (model, configuration) should serve each request to maximise timely accuracy under a miss target and a privilege budget? |
| Input | Scheduler telemetry at dispatch (run-queue, PSI 100 ms / 1 s), the pair, the time, and all past outcomes in the trace | Same, live on the device |
| Data | fit on split `profile` (3 traces), evaluate on split `test` (3 traces) | split `live` (42 runs) — leaderboard; `testbed/` to run new policies |
| Metrics | Brier, log-loss, ROC-AUC, ECE — on all requests and on **short-job** requests | timely Acc@1 / HR@3, miss rate, p50/p95/p99, tokens/s, UI jank, decision overhead |
| Hardware needed | none | Linux host with root and PSI |

### Protocol for Task A

```mermaid
flowchart LR
    P["split profile · 3 traces<br/>training seeds · light, moderate, heavy"] -->|"fit()"| E(("estimator"))
    E -->|"predict r̂ before execution"| T["split test · 3 traces<br/>unseen seed · moderate, heavy, phase"]
    T -->|"observe exec_ms · update()"| E
    T --> M["Brier · log-loss · AUC · ECE<br/>all requests and short jobs<br/>D ∈ {2, 5, 12} ms"]
```

Estimators are fitted once on the profiling split and then run **prequentially**: for each executed request they output a probability *before* seeing its latency and may update afterwards; state is reset at the start of every test trace. Labels are `exec_ms > D`. *Short-job* requests are those of every version except the 5.9-ms ensemble; their timeouts are caused by scheduler waits, which makes them the discriminating part of the benchmark (5,478 requests, 3.12 % timeouts at D = 5 ms). AUC counts tied scores as ½ (identical to `sklearn.metrics.roc_auc_score`).

### Leaderboard — Task A (D = 5 ms, sorted by short-job AUC)

Deadline D = 5 ms  |  7,254 requests (26.8% timeouts), 5,478 short-job requests (3.12% timeouts)

| Estimator | AUC (short) | Brier (short) | AUC (all) | Brier (all) | LogLoss (all) | ECE (all) |
|---|---:|---:|---:|---:|---:|---:|
| CRISP | 0.874 | 0.0277 | 0.989 | 0.0209 | 0.0823 | 0.0057 |
| CRISP-noCal | 0.872 | 0.0276 | 0.989 | 0.0209 | 0.0821 | 0.0049 |
| CRISP-noTel | 0.793 | 0.0294 | 0.982 | 0.0224 | 0.0941 | 0.0101 |
| Pair-EWMA | 0.792 | 0.0295 | 0.982 | 0.0223 | 0.0938 | 0.0065 |
| ALERT-style | 0.745 | 0.0302 | 0.978 | 0.0597 | 0.2416 | 0.1079 |
| Profiled-static | 0.711 | 0.0298 | 0.975 | 0.0225 | 0.0957 | 0.0064 |

<details>
<summary><b>D = 2 ms and D = 12 ms</b></summary>

Deadline D = 2 ms  |  7,254 requests (31.1% timeouts), 5,478 short-job requests (8.71% timeouts)

| Estimator | AUC (short) | Brier (short) | AUC (all) | Brier (all) | LogLoss (all) | ECE (all) |
|---|---:|---:|---:|---:|---:|---:|
| CRISP-noCal | 0.849 | 0.0684 | 0.968 | 0.0517 | 0.1718 | 0.0097 |
| CRISP | 0.848 | 0.0684 | 0.968 | 0.0517 | 0.1718 | 0.0097 |
| Pair-EWMA | 0.790 | 0.0733 | 0.956 | 0.0553 | 0.1867 | 0.0113 |
| ALERT-style | 0.781 | 0.0865 | 0.952 | 0.0917 | 0.3124 | 0.1184 |
| CRISP-noTel | 0.765 | 0.0744 | 0.950 | 0.0562 | 0.1920 | 0.0101 |
| Profiled-static | 0.717 | 0.0755 | 0.940 | 0.0570 | 0.1960 | 0.0089 |

Deadline D = 12 ms  |  7,254 requests (8.5% timeouts), 5,478 short-job requests (0.40% timeouts)

| Estimator | AUC (short) | Brier (short) | AUC (all) | Brier (all) | LogLoss (all) | ECE (all) |
|---|---:|---:|---:|---:|---:|---:|
| CRISP | 0.888 | 0.0040 | 0.968 | 0.0361 | 0.1213 | 0.0101 |
| CRISP-noCal | 0.885 | 0.0040 | 0.967 | 0.0358 | 0.1202 | 0.0121 |
| CRISP-noTel | 0.758 | 0.0040 | 0.958 | 0.0407 | 0.1316 | 0.0036 |
| Pair-EWMA | 0.684 | 0.0041 | 0.959 | 0.0378 | 0.1283 | 0.0048 |
| Profiled-static | 0.586 | 0.0040 | 0.946 | 0.0438 | 0.1386 | 0.0069 |
| ALERT-style | 0.500 | 0.0040 | 0.953 | 0.0504 | 0.1689 | 0.0395 |

</details>

Conditioning the tail on scheduler state is what separates the estimators: removing the telemetry from CRISP (CRISP-noTel) drops short-job AUC from 0.874 to 0.793, roughly to the level of a per-pair online frequency (Pair-EWMA, 0.792). The Gaussian global-slowdown model is competitive on Brier for short jobs but is poorly calibrated overall (ECE 0.108 vs 0.006), because it cannot represent the heavy tail; at D = 12 ms it assigns the same floor probability to every short job and does not rank them at all (AUC 0.500).

### Leaderboard — Task B (live, D = 5 ms, budget 10 tokens/s, miss target 2 %)

| Policy | light miss | moderate miss | heavy miss | phase miss | avg miss | avg timely Acc@1 | avg p99 (ms) | avg tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CRISP | 1.34% | 1.85% | 2.35% | 1.34% | **1.72%** | 47.9% | 6.05 | 12.0 |
| ALERT-style | 1.34% | 1.93% | 3.27% | 3.19% | **2.43%** | 47.9% | 6.49 | 10.6 |
| Reactive | 2.27% | 2.02% | 2.18% | 2.10% | **2.14%** | 44.8% | 7.23 | 7.9 |
| Static-Profiled | 0.25% | 0.34% | 0.17% | 0.59% | **0.34%** | 37.8% | 3.63 | 0.0 |
| Static-Max | 1.18% | 3.78% | 8.48% | 2.69% | **4.03%** | 47.5% | 7.21 | 0.0 |
| Static-Max-RT (no budget) | 0.34% | 0.25% | 0.08% | 0.17% | **0.21%** | 49.1% | 2.14 | 52.9 |

<details>
<summary><b>Ablation of CRISP (same runs)</b></summary>

| Policy | light miss | moderate miss | heavy miss | phase miss | avg miss | avg timely Acc@1 | avg p99 (ms) | avg tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CRISP | 1.34% | 1.85% | 2.35% | 1.34% | **1.72%** | 47.9% | 6.05 | 12.0 |
| CRISP w/o telemetry | 1.85% | 2.77% | 3.02% | 1.85% | **2.37%** | 47.8% | 6.38 | 14.1 |
| CRISP w/o online calibration | 2.27% | 2.18% | 7.98% | 3.11% | **3.88%** | 47.3% | 8.23 | 10.9 |
| CRISP w/o miss-price control | 1.18% | 2.18% | 4.37% | 2.52% | **2.56%** | 47.3% | 7.87 | 11.6 |

</details>

*Static-Max* serves the most accurate version whose isolated p99 meets *D* (TF-S-INT8) at default priority — the usual deployment-time choice. *Static-Profiled* picks the most accurate fixed pair that met the miss target and the budget during profiling; none did, so it falls back to the lookup table. *Static-Max-RT* ignores the budget and is shown as a latency floor (it uses 53 tokens/s, about 5× the budget).

### Trace datasheet

| Split | Traces | Requests | Collected with | Purpose |
|---|---:|---:|---|---|
| `profile` | 3 | 11,852 | uniform random (model, config) pairs; light / moderate / heavy; seeds 101–103; 100 s at 40 req/s | fitting estimators |
| `test` | 3 | 7,254 | uniform random pairs; moderate / heavy / **phase** (never profiled); seed 1; 60 s at 40 req/s | Task A |
| `live` | 42 | 50,022 | 9 policies × 4 regimes at D = 5 ms + 6 sensitivity runs; 45 s at 25 req/s | Task B |

<details>
<summary><b>Collection setup</b></summary>

* **Host.** Single-core x86-64 KVM guest, Intel Xeon @ 2.80 GHz (AVX-512), 3 GB RAM, Linux 6.18 (EEVDF scheduler, PSI enabled), ONNX Runtime 1.24 with one intra-op thread. All 48 traces were recorded on this host type (`host_cpu` in `traces.json`).
* **Processor configurations.** `DEF` = SCHED_OTHER nice 0, `BOOST` = SCHED_OTHER nice −8 (Android *urgent display*), `RT` = SCHED_FIFO priority 5. Privileged-dispatch price: 0 / 1 / 2 tokens.
* **Foreground.** 60 Hz render loop at nice −10; per-frame CPU work lognormal with a median of 2.5 ms.
* **Background.** Poisson job arrivals from a pool of 15 processes: `cpu` (compute loop), `burst` (2–10 ms bursts every 5–20 ms), `mem` (192 MB streaming working set); 60 % nice 0, 40 % nice 10. `light` / `moderate` / `heavy`: 0.25 / 0.6 / 1.2 jobs/s with mean durations of 2 / 3 / 4 s; `phase` alternates every 12 s between 0.05 and 2 jobs/s.
* **Model menu.** Personalised Markov-1 table, GRU-S (FP32), TF-S (INT8) and the ENS-3 ensemble — the Pareto front of 13 candidates (see [Results](#model-menu-lsapp-next-app-prediction)).
* **Privacy.** The traces contain no raw LSApp records and no personal data; prediction-correctness flags were computed on the public LSApp test split.

</details>

<details>
<summary><b>Schema of <code>requests.csv.gz</code></b></summary>

| Column | Unit | Meaning |
|---|---|---|
| `trace`, `split` | – | run name (as in `traces.json`) and split (`profile` / `test` / `live`) |
| `req_id` | – | request index within the run |
| `t_arrival_s` | s | arrival time (Poisson) relative to the start of the run |
| `queue_wait_ms`, `decision_ms` | ms | time between arrival and dispatch; runtime overhead (telemetry read + selection) |
| `t_decision_s`, `t_done_s` | s | when the pair was chosen; when the inference finished |
| `exec_ms` | ms | inference time of the chosen pair — the quantity whose tail Task A predicts |
| `e2e_ms` | ms | arrival → prediction, the latency of Task B |
| `model`, `model_idx` | – | version from the menu (empty / −1 if the request was dropped) |
| `config`, `config_idx` | – | `DEF` / `BOOST` / `RT` (0 / 1 / 2) |
| `runqueue` | tasks | runnable tasks besides the dispatcher at decision time (`/proc/loadavg`) |
| `psi_100ms`, `psi_1s` | fraction | CPU *some* stall share over the last 100 ms / 1 s (`/proc/pressure/cpu`) |
| `skipped` | 0/1 | dropped because the queue wait already exceeded the deadline |
| `miss` | 0/1 | `e2e_ms > D` of that run (always 0 in `profile` / `test`, which use D = 200 ms) |
| `top1_correct`, `top3_hit` | 0/1 | quality of the prediction on the LSApp test event served by the request |
| `policy_risk`, `policy_miss_price`, `policy_token_price`, `policy_calib_shift` | – | internal state of CRISP-family policies (empty otherwise) |

`ui_frames.csv.gz`: `trace, vsync_offset_s, frame_latency_s, cpu_work_s`. `bg_jobs.csv.gz`: `trace, t_s, active, job_id, job_type, job_nice`.

</details>

---

## 🚀 Quick start

```bash
git clone https://github.com/<owner>/crisp-contendbench.git && cd crisp-contendbench
pip install -e .                       # numpy + pandas only

python -m contendbench evaluate        # Task A leaderboards at D = 2, 5, 12 ms  (~1 s)
python -m contendbench live            # Task B leaderboard recomputed from the live traces
python -m contendbench check           # recompute every published number and compare: PASS / FAIL
```

**Write an estimator.** Subclass `RiskEstimator`, register it, run the harness:

```python
from contendbench import RiskEstimator, REGISTRY, evaluate, leaderboard_a

class MyEstimator(RiskEstimator):
    name = "mine"
    def fit(self, profile, menu):            # profile: list[Trace]; trace.executed() is a DataFrame
        super().fit(profile, menu); return self
    def reset(self):                         # called at the start of every test trace
        self.recent = []
    def predict(self, req, deadline_ms):     # req: model, config, runqueue, psi_100ms, psi_1s, t_decision_s
        return 0.5 if req.psi_100ms > 0.3 else 0.01
    def update(self, req, exec_ms, t_done_s, deadline_ms):
        self.recent.append(exec_ms)

REGISTRY["mine"] = MyEstimator
print(leaderboard_a(evaluate(["CRISP", "mine"], [5.0]), 5.0))
```

**Read the traces directly.**

```python
from contendbench import load_split
tr = load_split("live", prefix="main_crisp_phase")[0]
df = tr.executed()                          # one row per served request
ui = tr.sidecar("ui")                       # 60 Hz foreground frames of the same run
print(tr.meta["scenario"], df.groupby("config").exec_ms.quantile(0.99))
```

---

## 🧠 CRISP in one page

**Problem.** Request *t* arrives with relative deadline *D* and waits $w_t$ in the queue. The runtime picks a model version $m$ (accuracy $a_m$, isolated median latency $\tau_m$) and a processor configuration $c$ with privilege price $\pi_c$ (DEF 0, BOOST 1, RT 2 tokens). With miss indicator $e_t=\mathbb{1}[L_t>D]$, request rate $\rho$ and token budget $B$ per second:

```math
\max_{\{(m_t,c_t)\}}\ \liminf_{T\to\infty}\frac{1}{T}\sum_{t=1}^{T}\mathbb{E}\big[a_{m_t}\,\mathbb{1}\{L_t\le D\}\big]
\quad\text{s.t.}\quad
\limsup_{T\to\infty}\frac{1}{T}\sum_{t=1}^{T}e_t\le\alpha^{\star},\qquad
\limsup_{T\to\infty}\frac{1}{T}\sum_{t=1}^{T}\pi_{c_t}\le\frac{B}{\rho}
```

**① Model-normalised slowdown.** Latency is written as $L=\tau_m e^{z}$; the log-slowdown $z$ depends on the configuration and on contention far more than on the model, so outcomes of one model inform the risk of others on the same configuration.

**② Contention-conditioned tail tables.** Offline, uniformly random pairs are executed under training contention and their log-slowdowns stored per (configuration, version, state). The state $s_t$ = (run-queue bin, PSI-100 ms bin, persistence bit) costs about 20 µs to read (two procfs reads); the persistence bit records whether the last unprivileged request within 0.5 s was delayed by more than 1 ms, which captures the burstiness of scheduler waits. Sparse cells back off hierarchically. The risk is a smoothed empirical exceedance:

```math
\hat r_t(m,c)=\frac{\Big|\Big\{z\in\mathcal Z_{c,m,s_t}:\ z>\log\frac{D-w_t-\delta}{\tau_m}-b_{c,t}\Big\}\Big|+\tfrac12}{|\mathcal Z_{c,m,s_t}|+1}
```

**③ Online conformal shift.** After each request, the shift $b_c$ of the executed configuration tracks the $(1-\alpha^\star)$ tail quantile, re-centring the tables when the device departs from profiled conditions:

```math
b_{c_t,t+1}=b_{c_t,t}+\eta_b\Big(\mathbb 1\{z_t>\hat q_{1-\alpha^\star}+b_{c_t,t}\}-\alpha^\star\Big)
```

**④ Priced selection with closed-loop control.** A miss price $\mu_t$ and a token price $\lambda_t$ turn the two long-run constraints into a per-request objective (a Lagrangian relaxation), and are adjusted from realised outcomes:

```math
(m_t,c_t)=\arg\max_{(m,c):\ \hat r_t\le r_{\max}}\ a_m\big(1-\hat r_t(m,c)\big)-\mu_t\,\hat r_t(m,c)-\lambda_t\,\pi_c
```

```math
\log\mu_{t+1}=\log\mu_t+\frac{\gamma}{\alpha^\star}\big(e_t-\alpha^\star\big),\qquad
\lambda_{t+1}=\Big[\lambda_t+\eta_\lambda\Big(\pi_{c_t}-\frac{B}{\rho}\Big)\Big]^{+}
```

Summing the miss-price update telescopes to an exact identity that holds for *any* sequence of contention states and estimation errors — whenever $\log\mu_t$ stays bounded, the realised miss rate converges to the target at rate $O(1/T)$:

```math
\frac{1}{T}\sum_{t=1}^{T}e_t=\alpha^\star+\frac{\alpha^\star}{\gamma\,T}\,\log\frac{\mu_{T+1}}{\mu_1}
```

```mermaid
flowchart LR
    R["Intent request<br/>deadline D"] --> E
    T["Scheduler telemetry<br/>run-queue · PSI · persistence"] --> E
    E["Timeout-risk estimator<br/>tail tables + shift b_c"] --> S["Priced selector<br/>a·(1−r) − μ·r − λ·π"]
    S --> X["Execute (model, config)<br/>DEF · BOOST · RT"]
    X -->|"log-slowdown z"| C1["b_c · quantile tracking"]
    X -->|"miss e_t"| C2["μ · multiplicative update"]
    X -->|"tokens π_c"| C3["λ · dual ascent"]
    C1 --> E
    C2 --> S
    C3 --> S
```

<details>
<summary><b>Hyper-parameters (identical in every experiment)</b></summary>

| Symbol | Value | Role |
|---|---|---|
| $\alpha^\star$ | 0.02 | target deadline-miss rate |
| $\eta_b$ | 0.06 | step of the conformal shift, clipped to [−1.5, 2.5] |
| $\gamma$ | 0.012 | step of the miss price, $\mu_1=1$, clipped to [0.05, 50] |
| $\eta_\lambda$ | 10⁻³ | step of the token price |
| $r_{\max}$ | 0.5 | pairs above this risk are never chosen |
| $\delta$ | 0.05 ms | margin for decision overhead |
| $n_{\min}$ | 60 | minimum samples per table cell before back-off |
| state bins | run-queue 0–5+, PSI-100 ms {<0.05, <0.3, <0.7, ≥0.7}, persistence (0.5 s, 1 ms) | contention state |

</details>

---

## 📊 Results

### Contention makes short-job latency heavy-tailed

<p align="center"><img src="docs/fig_motivation.png" width="560" alt="Latency CDFs under contention"/></p>

Profiled inference latency under training contention (pooled light/moderate/heavy, uniform random pairs):

| Version | Config | Runs | p50 (ms) | p99 (ms) | P(> 2 ms) | P(> 5 ms) | P(> 12 ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Markov-1 (lookup) | DEF | 949 | 0.05 | 10.37 | 9.2 % | 3.5 % | 0.8 % |
|  | BOOST | 997 | 0.05 | 8.29 | 11.2 % | 3.4 % | 0.6 % |
|  | RT | 923 | 0.04 | 0.13 | 0.0 % | 0.0 % | 0.0 % |
| GRU-S (FP32) | DEF | 953 | 0.28 | 11.49 | 11.1 % | 3.5 % | 0.9 % |
|  | BOOST | 933 | 0.29 | 10.57 | 12.4 % | 3.5 % | 1.0 % |
|  | RT | 993 | 0.25 | 0.58 | 0.0 % | 0.0 % | 0.0 % |
| TF-S (INT8) | DEF | 987 | 0.45 | 11.17 | 12.2 % | 4.3 % | 0.9 % |
|  | BOOST | 1,031 | 0.46 | 10.86 | 14.5 % | 4.8 % | 0.9 % |
|  | RT | 1,032 | 0.41 | 1.14 | 0.5 % | 0.2 % | 0.1 % |
| ENS-3 (ensemble) | DEF | 1,000 | 13.97 | 48.72 | 100.0 % | 100.0 % | 57.7 % |
|  | BOOST | 1,040 | 10.32 | 29.12 | 100.0 % | 100.0 % | 33.0 % |
|  | RT | 1,010 | 6.78 | 13.76 | 100.0 % | 100.0 % | 2.2 % |

### Model menu (LSApp next-app prediction)

Five architectures were trained on 213,496 de-duplicated app-open events of 291 users (per-user chronological 70/10/20 split), exported to ONNX, quantised to INT8 and combined into ensembles; the Pareto front of the 13 candidates (isolated latency vs. validation Acc@1) forms the runtime menu.

| Version | Architecture | Params | Test Acc@1 | Test HR@3 | Isolated p50 | Isolated p99 |
|---|---|---:|---:|---:|---:|---:|
| **Markov-1 (lookup)** | personalised first-order transition table | — | 39.2 % | 66.4 % | 2.4 µs | 6.5 µs |
| **GRU-S (FP32)** | GRU, d = 64, K = 16 | 59 k | 50.7 % | 75.6 % | 58.9 µs | 226.2 µs |
| **TF-S (INT8)** | causal Transformer, d = 64, 2 layers, K = 16, dynamic INT8 | 134 k | 50.9 % | 76.4 % | 150.4 µs | 426.1 µs |
| **ENS-3 (ensemble)** | probability average of TF-L (d = 256, 4 layers, K = 64), TF-S, GRU-S | 3.50 M | 51.5 % | 77.4 % | 5.90 ms | 14.92 ms |

<sub>LSApp test split: 42,810 next-app events. TF-L alone reaches 47.2 % test Acc@1, i.e. larger Transformers do not pay off on this data; INT8 changes validation Acc@1 by at most 0.2 points.</sub>

### Live comparison

<p align="center"><img src="docs/fig_main.png" width="560" alt="Live comparison"/></p>

Across the four regimes CRISP averages **1.72 %** misses at **47.9 %** timely Acc@1, using **12.0 tokens/s**. The deployment-time choice exceeds the 2 % target in 3 of 4 regimes (up to 8.48 % under heavy contention), ALERT-style in 2 of 4, and CRISP in 1 of 4 (2.35 % at worst). Reactive escalation loses 3.1 points of timely accuracy because it downgrades the model whenever tokens run out. A CRISP decision takes 356 µs at the median, charged to the deadline in all results.

### Adaptation under a never-profiled regime

<p align="center"><img src="docs/fig_phase.png" width="560" alt="Phase scenario"/></p>

The *phase* regime alternates every 12 s between near-idle and burst periods and is absent from profiling. During bursts CRISP dispatches 19.8 % of requests in RT against 7.6 % in idle periods, and misses 2.31 % of burst requests; ALERT-style, whose slowdown estimate is driven only by observed latencies, misses 4.63 %.

### Sensitivity to deadline and budget

| Setting (moderate regime) | Policy | Timely Acc@1 | Miss | Tokens/s |
|---|---|---:|---:|---:|
| D = 2 ms, B = 10 | CRISP | 43.0 % | 4.87 % | 30.8 |
|  | ALERT-style | 48.1 % | 1.43 % | 52.8 |
| D = 5 ms, B = 10 | CRISP | 47.9 % | 1.85 % | 11.1 |
|  | ALERT-style | 48.8 % | 1.93 % | 10.6 |
| D = 12 ms, B = 10 | CRISP | 48.6 % | 0.25 % | 10.4 |
|  | ALERT-style | 49.1 % | 0.42 % | 10.6 |
| D = 5 ms, B = 5 | CRISP | 48.6 % | 2.43 % | 13.2 |
| D = 5 ms, B = 10 | CRISP | 47.9 % | 1.85 % | 11.1 |
| D = 5 ms, B = 20 | CRISP | 48.5 % | 2.02 % | 20.7 |

---

## 🔁 Reproducing the paper

Every table and number can be regenerated from the released traces alone (`python -m contendbench check | evaluate | live`). Re-collecting the traces requires a Linux host with root and pressure-stall information:

```mermaid
flowchart LR
    A["LSApp<br/>experiment.py prep"] --> B["5 architectures<br/>train.py"]
    B --> C["ONNX · INT8 · ensembles<br/>experiment.py post"]
    C --> D["Pareto menu<br/>experiment.py menu"]
    D --> E["profiling runs<br/>experiment.py run"]
    E --> F["tail tables<br/>experiment.py tables"]
    F --> G["test + live runs<br/>experiment.py run"]
    G --> H["contendbench export"]
    H --> I["contendbench evaluate · live"]
```

```bash
pip install -e ".[testbed]"
cd testbed && sudo python experiment.py reproduce      # downloads LSApp, trains, profiles, runs all live experiments
```

| Stage | Approximate wall time on one 2.8 GHz core |
|---|---|
| data preparation | ≈ 1 min |
| training 5 architectures | ≈ 1 h (TF-L dominates: ≈ 2 min per FP32 epoch, 12 epochs) |
| quantisation, accuracy of 13 candidates, isolated latency | ≈ 15 min |
| profiling + test traces (3 × 100 s, 3 × 60 s) | ≈ 10 min |
| 36 live runs + 6 sensitivity runs (45 s each) | ≈ 40 min |

---

## 📐 Measurement conditions

* **Host.** All 48 traces were recorded on one host type: a single-core x86-64 KVM guest (Intel Xeon @ 2.80 GHz, AVX-512, 3 GB), Linux 6.18 with the EEVDF scheduler, ONNX Runtime 1.24 with one intra-op thread. On one core, foreground, background and inference compete for the same processor, and the processor configuration is realised as the Linux scheduling class (DEF = nice 0, BOOST = nice −8, RT = SCHED_FIFO 5), mirroring Android thread-priority classes. On multi-core SoCs the configuration set additionally enumerates core clusters and accelerators; the formulation is unchanged.
* **Runs.** Each live leaderboard entry is one 45-s run (1,191 requests) per (policy, regime) under a shared seed, so all policies face the identical contention schedule, arrival times and inputs.
* **Budget.** The token price acts on long-run averages; over 45-s runs CRISP used 12.0 tokens/s against a budget of 10. At D = 2 ms every unprivileged request is at risk and both CRISP (30.8 tokens/s) and ALERT-style (52.8 tokens/s) exceed the budget.
* **Accuracy ladder.** On LSApp the ladder is flat at the top (ENS-3 is 0.6 points above TF-S-INT8) and ENS-3 cannot meet 5 ms in any configuration, so the value of selection at D = 5 ms lies mainly in avoiding misses and in not falling back to the 39.2 %-accurate lookup table.

---

## 📄 Paper

**Deadline-Aware Model and Processor Selection for On-Device Intent Prediction.** Wenbin Shang (University of Glasgow) and Tingjie Chen (Intel). Preprint, 2026.

<details>
<summary><b>Note on AUC values (repository v1.0 vs. preprint v1)</b></summary>

This repository reports ROC-AUC with tied scores counted as ½ (Mann–Whitney U with mid-ranks; identical to `sklearn.metrics.roc_auc_score`). Preprint v1 computed AUC with ties broken by sequence order. All other metrics are reproduced exactly from the traces (maximum absolute difference 6 × 10⁻¹⁷ for Brier, log-loss and ECE; 9 × 10⁻¹⁴ for every live metric), and `python -m contendbench check` verifies this. AUC values differ by at most 0.003 for CRISP and its ablations; the two estimators with heavily tied predictions change more:

| Short-job AUC | D = 2 ms | D = 5 ms | D = 12 ms |
|---|---|---|---|
| ALERT-style, preprint v1 → v1.0 | 0.781 → 0.781 | 0.744 → 0.745 | **0.317 → 0.500** |
| Profiled-static, preprint v1 → v1.0 | 0.701 → 0.717 | 0.692 → 0.711 | 0.564 → 0.586 |

At D = 12 ms the Gaussian model assigns the same floor probability to every short-job request and therefore does not rank them at all (AUC = 0.5). The v1 values are kept in `results.json` (`preprint_v1`) and are reproduced by `contendbench.auc_ordinal`.

</details>

## 📚 Citation

```bibtex
@misc{shang2026crisp,
  title  = {Deadline-Aware Model and Processor Selection for On-Device Intent Prediction},
  author = {Shang, Wenbin and Chen, Tingjie},
  year   = {2026},
  note   = {Preprint, SSRN. Code and ContendBench traces: https://github.com/<owner>/crisp-contendbench}
}
```

GitHub's *Cite this repository* button uses [`CITATION.cff`](CITATION.cff). Please also cite LSApp when using the models or prediction-correctness flags:

```bibtex
@article{aliannejadi2021lsapp,
  title   = {Context-Aware Target Apps Selection and Recommendation for Enhancing Personal Mobile Assistants},
  author  = {Aliannejadi, Mohammad and Zamani, Hamed and Crestani, Fabio and Croft, W. Bruce},
  journal = {ACM Transactions on Information Systems},
  volume  = {39}, number = {3}, articleno = {29}, year = {2021}
}
```

## ⚖️ License

* **Code** (`contendbench.py`, `testbed/`): [MIT](LICENSE).
* **Traces and results** (`traces/`, `results.json`): © 2026 Wenbin Shang and Tingjie Chen, [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The traces contain no raw LSApp records; LSApp itself is obtained from its authors.

## 🙏 Acknowledgements

The next-app models are trained on [LSApp](https://github.com/aliannejadi/LSApp) (Aliannejadi et al., ACM TOIS 2021). The runtime builds on [ONNX Runtime](https://onnxruntime.ai) and [PyTorch](https://pytorch.org), and on the Linux pressure-stall information interface. The ALERT-style baseline follows Wan et al., *ALERT: Accurate Learning for Energy and Timeliness*, USENIX ATC 2020; the online calibration follows adaptive conformal inference (Gibbs & Candès, NeurIPS 2021) and conformal PID control (Angelopoulos et al., NeurIPS 2023).

## 📝 Changelog

* **v1.0.0 (2026-12-11)** — first public release: 48 real-device traces, the `contendbench` harness with six reference estimators, the live testbed, and reproduction tests. ROC-AUC is reported tie-aware (ties count ½); see [Paper](#-paper) for how this relates to the AUC values of preprint v1. All other published metrics are recomputed exactly from the traces.
