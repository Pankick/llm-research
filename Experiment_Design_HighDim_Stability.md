# Paper 1 — Experiment Design: High-Dimensional Output-Distribution Stability

### Tracking the full token probability distribution as a distribution-valued time series

**Status:** Draft for review (decision points flagged in §10). Extends `Paper1_Experiment_Plan.md` — does not replace it. Where the plan already specifies something (arms, panel, hardware), this document inherits it and focuses on the *measurement-and-tracking layer* for high-dimensional output distributions.

---

## 1. What this document adds

The Paper 1 plan measures stability through **scalar functionals** (entropy, forced-reference NLL, top-1) and a **small set of pairwise divergences** (JSD/KL/TV) computed on the union of top-k supports. That is the right backbone. The open question you raised is more ambitious:

> Can we have the model emit the probability over *all* tokens, treat that full distribution as a high-dimensional object, and track it over sessions with time-series techniques?

Short answers (developed below):

1. **Yes, the full distribution is available** on open-weight models — one forward pass gives logits over the entire vocabulary (≈152k tokens for Qwen2.5; `config.vocab_size = 151,936`). This is exactly the control black-box API studies cannot have.
2. **No, you should not track the raw ≈152k-dim vector directly** as a time series. The tail is numerically dominated by floating-point jitter (your own §2 MPS non-determinism), the dimensions are not independent, and per-dimension testing explodes multiplicity. The signal lives in (a) summary functionals, (b) divergence-to-reference, and (c) a low-dimensional projection of the effective support.
3. **Yes, the reduced representation can be tracked with time-series techniques** — this is precisely *functional / distribution-valued time series* plus *high-dimensional changepoint detection*. Named methods in §6.

The design below is organized as four **measurement tiers** (A–D, increasing dimensionality) and a layer of **time-series tests** applied to each tier.

---

## 2. The object being tracked

Fix an item *q* and a probe position *τ* (see §7). Each **session** *t* produces a categorical distribution over the vocabulary *V*:

  p_t(q, τ) ∈ Δ^{|V|−1},  |V| ≈ 151,936

Indexing the experiment:

| Axis | Symbol | Typical size |
|------|--------|--------------|
| Item (panel problem) | q | 100 (pilot) → 250 (main) |
| Session (time index) | t | 24 per arm (12 pre, 12 post) |
| Probe position | τ | 1–3 canonical positions per item |
| Vocabulary (distribution support) | V | ≈152k |

So the full object is a **tensor time series** of shape `(items × positions × |V|)` indexed by session. "High-dimensional stability" = asking whether the slice `p_t(q, τ)` is a stationary stochastic process in *t*, and whether an intervention at session *M* induces a detectable structural break.

**Why temperature matters (inherited from §5 of the plan):** within a frozen condition the weights are fixed, so the *distribution* `p_t` changes across sessions only through (i) sampling realizations that condition later positions and (ii) MPS floating-point non-determinism. The teacher-forced distributional probes (Tier 1 of the plan) are deterministic up to FP jitter — that jitter is the noise floor you must characterize before any break is credible.

---

## 3. Design principle: reduce before you track

Tracking all ≈152k dimensions is the wrong default, for four concrete reasons:

1. **FP-jitter tail.** Most of the mass sits in a handful of tokens; the remaining ~151k entries are ≤1e-6 and move at the level of MPS non-determinism. KL divergence is *unbounded and tail-sensitive* — it will amplify exactly this noise. Prefer bounded divergences (JSD, Hellinger, TV) or restrict to the effective support.
2. **Non-independence.** Vocabulary dimensions are strongly correlated (synonyms, morphological variants, the embedding geometry). Per-dimension univariate tests violate independence and waste power.
3. **Multiplicity.** 152k simultaneous stationarity tests require brutal correction; nothing survives, or everything does.
4. **Interpretability.** A break in "dimension 88,402" is meaningless for the SR 11-7 early-warning framing (§12 of the plan). A break in *entropy* or *semantic centroid* is reportable.

The effective support — `1/Σ p_i²`, the **participation ratio** — is typically tens to low hundreds of tokens for a confident math model. That, plus a few scalar summaries, is where the trackable signal lives.

---

## 4. Measurement tiers (increasing dimensionality)

### Tier A — Scalar functionals of each distribution → univariate series

Reduce `p_t` to interpretable scalars, each becoming a univariate series in *t*:

| Functional | Definition | What it captures |
|-----------|------------|------------------|
| Shannon entropy | H(p) = −Σ pᵢ log pᵢ | overall uncertainty |
| Rényi spectrum | H_α = (1−α)⁻¹ log Σ pᵢ^α, for α ∈ {0.5, 2, ∞} | tail vs. peak concentration; α=∞ is min-entropy = −log max pᵢ |
| Participation ratio | PR = 1 / Σ pᵢ² = exp(H₂) | effective # of "live" tokens |
| Top-1 probability | max pᵢ | decisiveness at the probe |
| Top-k mass | Σ_{i∈topk} pᵢ | concentration in the head |
| Forced-reference NLL | −log p(canonical_solution) | belief in the correct answer (headline signal, plan §6) |

The **Rényi spectrum** is the cheap way to summarize distribution *shape* without keeping all dimensions: tracking H_{0.5}, H_1, H_2, H_∞ jointly tells you whether a shift is in the peak, the body, or the tail.

> **Note vs. smoke test:** `run_smoke_10x100.py` forces only `\n#### <gold>` (belief in the bare number). The plan's forced-reference NLL forces the *full canonical solution string*. These are different signals; the canonical-solution version is the one to track for RQ3. The panel JSON must carry the full solution string per item.

### Tier B — Divergence-to-reference → scalar distance series

Pick a fixed reference distribution per (item, position) — pooled baseline sessions, or session 0. Each session yields a distance:

| Divergence | Range | Smoothing needed | Notes |
|-----------|-------|------------------|-------|
| Jensen–Shannon | [0, 1] bits | no | default; bounded, symmetric |
| Hellinger | [0, 1] | no (handles zeros) | true metric; good for support changes |
| Total variation | [0, 1] | no | ½ L1; interpretable as max prob gap |
| KL(p_t ‖ p_ref) | [0, ∞) | yes (add-ε or uniform mix λ) | sensitive but tail-noisy — use with care |
| Sliced-Wasserstein over token **embeddings** | [0, ∞) | no | the only one that respects *semantic* geometry: mass moving to a nearby synonym ≈ small; to an unrelated token ≈ large |

Sliced-Wasserstein is the high-value addition the plan does not yet have: KL/JSD treat tokens as exchangeable symbols, so "7" → "8" and "7" → "elephant" look equally different. Embedding the support and computing optimal transport (sliced for tractability in ≈152k-dim) makes the divergence semantically meaningful — directly relevant to your XAI framing.

**Support alignment:** compute KL/JSD/TV on the **union of top-k supports** across the two distributions, in float32 (already your plan's convention). Document k and the smoothing λ — results are sensitive to both.

### Tier C — Low-dimensional projection → multivariate vector series

Keep more than a scalar without keeping 152k dims. Build a fixed projection once, then track the score vector:

- **Union-of-top-k PCA / random projection.** Take the union of top-k supports across all sessions of an arm (a few hundred tokens), stack the (smoothed, log- or sqrt-transformed) probability vectors, and project to d ≈ 10–50 via PCA (or Johnson–Lindenstrauss random projection for a fixed, leakage-free basis). Track the d-dim score series.
- **Functional PCA (FPCA).** Treat each distribution as a function over an ordered/embedded token axis; decompose into principal component *functions*; track the PC *scores* as a low-dim multivariate series. This is the canonical "distribution-as-data" reduction and connects cleanly to functional-time-series theory (§6).

The output is a genuine **multivariate time series** of modest dimension, suitable for VAR, multivariate control charts, and multivariate changepoint methods.

### Tier D — Set-level two-sample distances between session blocks

Instead of a per-session scalar, compare the *set* of distributions (or response embeddings) in a pre-window to a post-window:

- **MMD** (kernel maximum mean discrepancy, permutation p-value) — already in plan §8; here applied to the *distribution* objects via a kernel on distributions, or to response embeddings.
- **Energy distance** — second-opinion, non-parametric.
- **Graph-based two-sample (Chen–Zhang)** — robust in high dimension / small sample, good when |V| ≫ sessions.

Tier D is your direct stationarity-in-distribution test across the known break.

---

## 5. From distributions to a time series: the formal framing

Each tier converts the high-dimensional object into something a time-series method consumes:

```
p_t (≈152k-dim)
   │
   ├── Tier A ─► scalar functional series  s_t ∈ ℝ          (entropy, NLL, PR, …)
   ├── Tier B ─► divergence-to-ref series  d_t ∈ ℝ₊         (JSD, Hellinger, SW)
   ├── Tier C ─► projected score series    z_t ∈ ℝ^{10–50}  (PCA / FPCA scores)
   └── Tier D ─► block two-sample stat      T(pre, post)     (MMD, energy, graph)
```

Stationarity question (RQ1): is each series stationary on the baseline arm A0?
Detection question (RQ2): is the break at session *M* recovered, how fast (latency), at what false-alarm cost?
Leading-indicator question (RQ3): does the changepoint in the distributional series (A/B) precede the changepoint in the accuracy series?

---

## 6. Time-series techniques per tier

| Layer | Method | Applies to | Library |
|-------|--------|------------|---------|
| Stationarity (univariate) | ADF, KPSS, Phillips–Perron; ACF / Ljung–Box | Tier A, B | `statsmodels` |
| Changepoint (univariate) | CUSUM, PELT, Binary Segmentation, BOCPD | Tier A, B | `ruptures`, `bayesian_changepoint_detection` |
| Multivariate control charts | Hotelling T², MEWMA (small-shift sensitive) | Tier C | custom / `statsmodels` |
| Multivariate / high-dim changepoint | E-divisive (energy, `ecp`), kernel changepoint (KCP, `ruptures` rbf cost), graph-based (Chen–Zhang) | Tier C, D | `ruptures`, `ecp` (R) / port |
| Distribution two-sample | MMD (permutation), energy distance | Tier D | custom |
| Functional time series | FPCA + change-in-mean test for functional data (Horváth–Kokoszka–Rice family) | Tier C (FPCA) | custom |

**Recommended primary stack** (keeps the analysis legible to a committee):

- RQ1: ADF + KPSS on Tier-A functionals and Tier-B JSD/Hellinger; Ljung–Box for autocorrelation. Guard constant/all-NaN series (you already do this in `stability_tests.py`).
- RQ2: **KCP (kernel changepoint)** on the Tier-C projected vectors as the high-dimensional headline detector, cross-checked with univariate PELT/CUSUM on Tier-A/B; **E-divisive** as the non-parametric multivariate second opinion. Score every method on detection rate, **latency**, and false-alarm rate calibrated on A0.
- RQ3: compare changepoint *locations* across tiers — does the entropy/NLL/JSD break (A/B) lead the accuracy break (plan Tier 2)? Report the lead in sessions.

KCP and E-divisive are the two methods that genuinely answer "track the distribution in high dimension over time": both consume the multivariate/embedded representation directly and test for a change in the underlying distribution without assuming a parametric form.

---

## 7. Measurement protocol (the fiddly but decisive details)

- **Probe positions τ.** Track at most three canonical positions per item to keep the tensor manageable: (1) first generated token after the prompt; (2) the token immediately after `####` under teacher forcing (the answer-commit position); (3) optionally a fixed mid-CoT position. Tracking the distribution at *every* generated position is a tensor time series and almost never worth it — fix the probes.
- **Reference choice.** Per-(item, position) reference = pooled mean over the *pre* sessions of the baseline arm, held fixed. Do **not** recompute the reference inside the post window (leakage — would mask the break).
- **Smoothing.** For KL only: mix with uniform, p̃ = (1−λ)p + λ·u, λ small and **documented**; or add-ε in log-space. JSD/Hellinger/TV need none.
- **Precision.** All divergence math in float32 on the union-of-top-k support; record the per-item FP-jitter of each functional (your smoke test's 3× repeat) as the noise floor.
- **k (top-k).** Sweep k ∈ {20, 50, 200} once in the pilot; report sensitivity. Effective support (PR) tells you a defensible k.

---

## 8. What "high-dimensional" buys you over the existing plan

The scalar plan can already detect a break in *average* uncertainty. The high-dimensional tiers add:

1. **Shape sensitivity** — a shift that preserves entropy but moves mass between tokens (e.g., a persona change that swaps phrasing without changing confidence) is invisible to entropy alone but shows up in JSD/SW and Tier-C projections.
2. **Semantic direction** — sliced-Wasserstein over embeddings says *where* the mass went, not just that it moved.
3. **Earlier detection** — Tier-C/D distributional shifts plausibly precede the binary accuracy flip; that lead is the RQ3 headline and the bridge to Paper 3.

This is a testable claim, not an assumption: A0 calibrates the noise floor, and the leading-indicator analysis measures whether the lead is real.

---

## 9. Mapping onto the six-file pipeline

| File | Additions for high-dimensional tracking |
|------|------------------------------------------|
| `config.py` | probe-position set; reference-window policy; k sweep; smoothing λ; projection dim d; embedding model for SW |
| `sampler.py` | return full-vocab logits at probe positions (teacher-forced); persist as sparse top-k + tail-mass summary, not dense 152k (storage) |
| `metrics.py` | Rényi spectrum, participation ratio, Hellinger, sliced-Wasserstein over token embeddings, union-of-top-k alignment, PCA/FPCA projection |
| `stability_tests.py` | KCP + E-divisive + MEWMA/T² wrappers, detection scoring (latency, FA); keep ADF/KPSS + NaN guards |
| `visualize.py` | functional-series plots with true vs. detected breaks; Tier-C score trajectories; lead/lag plot for RQ3 |
| `run_experiment.py` | `--probe`, `--tier {A,B,C,D}`, reuse `--load_results` to cache logits across analysis reruns |

**Storage caution:** dense 152k-float logits × items × positions × sessions is large. Persist top-k (k≈512) indices+values plus a scalar tail-mass remainder; this is lossless for every metric above except full-vocab KL (which §3 argues against anyway).

---

## 10. Decision points (need your sign-off before build)

1. **Primary high-dim detector:** KCP (kernel changepoint) vs. E-divisive as the headline RQ2 method. *Recommend KCP primary, E-divisive as second opinion.*
2. **Projection:** union-of-top-k PCA vs. FPCA for Tier C. *Recommend top-k PCA first (simpler, leakage-controlled); FPCA if reviewers want the functional-data framing.*
3. **Semantic divergence:** include sliced-Wasserstein over embeddings now, or defer? It adds an embedding dependency and compute. *Recommend include — it is the main conceptual gain.*
4. **Probe count:** 1 position (first token, matches smoke test) vs. 2–3. *Recommend 2 (first token + answer-commit).*
5. **Storage format:** top-512 sparse + tail mass. Confirm k cap.
6. **Scope:** is this its own methods subsection of Paper 1, or a standalone Paper? It is heavy enough to be either.

## 11. Validity threats specific to high-dimensional tracking

- **FP-jitter masquerading as drift** → bounded divergences; restrict to effective support; per-item jitter floor from the 3× teacher-forced repeat.
- **Smoothing/k sensitivity** → report the k and λ sweep, not a single setting.
- **Reference leakage** → freeze the reference on pre-window only.
- **Multiplicity across items** → aggregate per-item series to a panel statistic (mean divergence, or proportion of items flagged) before testing, rather than 250 independent tests.
- **Projection instability** → fix the PCA/random-projection basis once on a held-out pilot block so the basis itself does not drift.

## 12. What each tier produces for the paper

- Tier A → the stationarity result + noise floor (RQ1), continuous with the existing plan.
- Tier B → divergence-series detection benchmark, incl. the semantic (SW) signal absent from prior work.
- Tier C → the high-dimensional changepoint benchmark: method × intervention × {detection rate, latency, FA}.
- Tier D → the formal pre/post distribution-shift test (MMD/energy/graph) — the cleanest "is the process stationary in distribution" statement.
- A/B lead over accuracy → the RQ3 leading-indicator headline, connecting distributional drift to task failure and to the SR 11-7 early-warning framing.

---

*Draft — sections marked in §10 await sign-off before implementation. Inherits hardware, arms, and panel from `Paper1_Experiment_Plan.md`.*
