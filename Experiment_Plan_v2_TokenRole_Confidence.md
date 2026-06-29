# Experiment Plan v2 — Token-Role-Localized Single-Pass Confidence

### "Where does the correctness signal live in one decode? The arithmetic tokens, not the answer."

**Status:** Repositioned plan after a literature review (June 2026). Supersedes the framing in
the earlier one-pass notes. Builds on the existing pipeline (`one_pass_confidence.py`,
`METRICS.md`) and the n=200 Qwen2.5 results already collected.

---

## 1. Why reposition

The original framing — "single-pass softmax entropy predicts answer correctness" — is, on
its own, **already a saturated subfield** as of mid-2026 (see §2). Before investing more, the
plan is narrowed to the one claim that the closest prior work does **not** make: that the
single-pass correctness signal is concentrated at the **calculation/numeric tokens**, while
the **final-answer token is saturated and uninformative** — a *token-role* localization,
measured in one greedy decode with no sampling, teacher-forcing, or trained probe.

---

## 2. What is already published (related work)

Methods for predicting LLM answer correctness from its own distribution fall into six
families. The first column is the family; "cost" is forward passes / extra machinery.

| Family | Representative work | Mechanism | Cost |
|--------|--------------------|-----------|------|
| Multi-sample answer-distribution | **Semantic Entropy** (Kuhn 2023; Farquhar 2024, *Nature*); **Self-Consistency** (Wang 2023) | sample many completions, cluster by meaning / majority-vote, entropy over clusters | many passes |
| Answer-distribution trajectory | **Entropy Trajectory Shape** (2603.18940); **Conditional Entropy Reduction** (2508.20395) | track entropy of the *final answer* across reasoning steps; monotone decrease → correct | many passes / teacher forcing + inspector model |
| Single-pass token-level | **Mean Token Entropy** (standard baseline, AUROC ≈0.63 avg, ≈0.71–0.72 on GSM8K); **Entropy Area Score** (2508.20384); **TECP** (token-entropy conformal) | aggregate per-token entropy / log-prob over the whole generation | 1 pass |
| Hidden-state probe | **Semantic Entropy Probes** (2406.15927) | linear probe on hidden states approximates semantic entropy | 1 pass + trained probe |
| Verbalized / elicited | **Just Ask for Calibration** (2305.14975); **Confidence Before Answering** (2603.05881, Qwen2.5-3B, ECE 0.54→0.09) | ask the model to state confidence | 1 pass (+prompt) |
| Attention-based | **Attention Head Entropy Predicts Answer Correctness** (2602.13699, AUROC ≈0.88) | entropy of attention-head distributions | 1 pass |

**Findings from this literature that overlap with our earlier results (cannot be claimed as novel):**

1. **Token entropy → correctness on math is established.** GSM8K AUROC ≈0.71–0.72 for mean token entropy — essentially our `num_entropy`/trace numbers.
2. **Truncated top-k entropy ≈ full entropy.** At k=20 the correlation with full-vocab
   entropy is ≈0.999; the tail contributes negligibly. ⇒ our `trunc_entropy_20` is not a new
   signal. (The *renormalized* `head_entropy` is a different quantity and less covered.)
3. **"Confidently wrong" is published.** Conditional-Entropy-Reduction (App. B): "LLMs often
   display *lower* cross-entropy (higher confidence) on incorrect chains." = our 1.5B result.
4. **Answer-position overconfidence is published.** Entropy-Trajectory-Shape finding #1: token
   log-prob ECE rises monotonically with step depth (0.186→0.312). The answer is the latest,
   most miscalibrated position ⇒ our `ans_top1` saturation is a corollary, not a discovery.

**What the two closest papers do NOT do (verified by reading them in full):** both 2508.20395
and 2603.18940 measure the uncertainty of the **final answer** (teacher-forced answer-span
entropy, or sampled answer-distribution entropy) as a function of reasoning progress. The
**reasoning chain is their time axis / conditioning context, never the locus of measurement.**
Neither isolates entropy *at the calculation tokens the model emits* and pits it against
answer-token entropy as a single-pass predictor. That gap is the basis for v2.

---

## 3. Novelty statement (the defensible claim)

Within the single-pass token-level family, prior signals are **global** (mean/area token
entropy), **positional** (step-depth calibration), or target the **final answer**
(answer-span entropy). This work adds **semantic-role localization**:

> In a single greedy decode, the correctness-predictive uncertainty is concentrated at the
> **computation tokens** (where the model emits intermediate numbers/operators), not at the
> reasoning prose and not at the final answer token — and this locus, plus its predictive
> power, **shifts non-monotonically with model scale**.

Two differentiators from the closest work: (i) **no sampling, no teacher-forcing, no inspector
model, no trained probe** — one greedy pass, read the logits; (ii) the **token-role**
decomposition (calculation vs answer vs reasoning-prose) as the unit of analysis, rather than
sample-, position-, or answer-based decompositions.

---

## 4. Research questions

- **RQ1 (Locus).** Across token roles in a single decode — calculation/numeric, final-answer,
  full-trace — which carries the strongest correctness signal? Hypothesis: calculation-token
  entropy ≫ answer-token entropy.
- **RQ2 (Saturation).** Is answer-token confidence uninformative because it is saturated, and
  is that fully explained by step-depth overconfidence (a known effect) or is there residual
  role-specific structure?
- **RQ3 (Scale).** How do the locus and the predictive power change across model size (and
  across model family)? Hypothesis: non-monotonic — mid-size models are least confidence-legible.
- **RQ4 (Head-to-head).** Does the best single-pass token-role metric match or beat the
  published single-pass baselines (mean token entropy, entropy-area, perplexity) and approach
  the much more expensive answer-distribution-trajectory methods?

---

## 5. Design

### 5.1 Inference
Single greedy decode per problem (`do_sample=False`), full natural completion (EOS; 1024-token
backstop, cap-hits flagged `incomplete` and excluded). Per-step full-vocab softmax captured in
the same pass via `output_logits=True`. No sampling, teacher-forcing, or auxiliary model.

### 5.2 Models (capability gradient)
Primary family Qwen2.5-Instruct: **0.5B, 1.5B, 3B** (done) → add **7B** if it fits 16 GB bf16
(≈15 GB; else 4-bit or defer). Add a **second family** (Llama-3.2-1B/3B or Qwen3) to show the
scale pattern is not family-specific. This directly answers RQ3 and is the part least covered
by prior work.

### 5.3 Data
- Primary: **GSM-Symbolic main** (perturbed GSM8K; defeats memorization). Scale panel to
  n ≈ 500 for tighter CIs.
- Generalization: a second task where "calculation tokens" are well-defined — **MATH** (harder)
  or **GSM-Plus**. Establishes whether the calc-token locus is GSM-specific.

### 5.4 Metric basket (already implemented unless noted)
Token-role localizations of the per-step distribution functionals (entropy, top-1, margin):

- **Calculation/numeric (`num_*`)** — steps emitting digits/operators (`is_compute_tok`).
- **Final answer (`ans_*`)** — the answer-number tokens after `####`/`\boxed`.
- **Full trace** — all generated steps (`mean_*`, `max_*`, weakest-link `min_top1`).
- **Top-k entropy** — `trunc_entropy_{10,20}` (expected ≈ full entropy, included as a control)
  and `head_entropy_{10,20}` (renormalized; head competition).
- **To add:** **answer-span NLL** `−Σ_{t∈A} ln p_t(y_t)` — continuous replacement for the
  saturated `ans_top1`; and **reasoning-prose entropy** (non-numeric, non-answer tokens) to
  complete the three-way role split.

### 5.5 Baselines from the literature (for RQ4)
Implement and report alongside our metrics, single-pass where possible:
1. Mean token entropy / perplexity (global) — the standard baseline.
2. Entropy-area (sequence-level) — EAS-style.
3. Final-step / answer-span entropy (teacher-forced) — the answer-distribution proxy.
4. (Reference only, multi-pass) self-consistency @k and sampled answer-distribution entropy,
   to bracket how far a 1-pass signal is from the expensive ceiling.

### 5.6 Evaluation
- **Selective-prediction AUROC** per metric, with **bootstrap 95% CIs** (2,000 resamples) and
  **paired** bootstrap for metric-vs-metric and model-vs-model gaps (already scripted).
- **Calibration:** ECE / reliability for the probability-like metrics; answer-span NLL handled
  as a ranking signal.
- **Locus test (RQ1):** paired AUROC gap `num_* − ans_*` and `num_* − mean_*`, per model.
- **Scale test (RQ3):** AUROC-vs-size curves with CIs, per metric and family; test monotonicity.
- **Decomposition (RQ2):** regress correctness on answer-token confidence with step-depth /
  length controlled, to separate role from position.

---

## 6. Preliminary results already in hand (n=200, GSM-Symbolic main)

| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| accuracy | 0.39 | 0.595 | 0.805 |
| `num_entropy` AUROC | **0.761** [0.69,0.83] | 0.610 [0.53,0.69] | 0.616 [0.51,0.71] |
| `mean_entropy` AUROC | 0.728 | 0.605 | 0.667 |
| `ans_top1` AUROC | 0.687 | **0.550** [0.47,0.63] | 0.766 |

- `num_entropy` is the best single-pass signal for the two smaller models (anti-dilution holds).
- The capability gradient is **non-monotonic**: confidence legibility dips at 1.5B. The only
  statistically robust cross-model change at 3B is `ans_top1` recovering (Δ vs 1.5B +0.217,
  P=1.0); the trace/entropy metrics are flat 1.5B→3B (CIs cross 0).
- 0.5B > 1.5B for `num_entropy` is significant (Δ +0.148, P≈0.999).

These are consistent with the plan's hypotheses but underpowered (n=200, 3 sizes, 1 family).

---

## 7. Experiments to run (in order)

1. **Add answer-span NLL + reasoning-prose entropy** to the basket; re-run the 3 sizes — does a
   continuous answer metric confirm or overturn the `ans_top1` saturation story?
2. **Scale the panel** to n≈500 (GSM-Symbolic main) and re-bootstrap — tighten all CIs.
3. **Add 7B (and a second family)** — turn the 3-point gradient into a real curve; test whether
   the non-monotonicity replicates across families (RQ3).
4. **Implement the literature baselines** (mean entropy, entropy-area, answer-span entropy) and
   run the head-to-head (RQ4); position our calc-token metric against them.
5. **Second dataset** (MATH or GSM-Plus) — does the calc-token locus generalize beyond GSM (RQ1)?
6. **Position/role decomposition** (RQ2) — control for step depth to show the calc-token signal
   is not merely the known step-depth calibration effect re-described.

---

## 8. Validity threats

- **Duplication risk (primary).** The single-pass-entropy framing is crowded; the contribution
  must be stated as *token-role locus + scale behavior + 1-pass efficiency*, explicitly
  contrasted with 2508.20395, 2603.18940, EAS, and TECP. Mitigation: §3 framing + RQ4 baselines.
- **Answer-saturation is partly pre-empted** by step-depth ECE results → emphasize the *positive*
  calc-token claim and the RQ2 position-controlled analysis, not the answer-token negative alone.
- **`trunc_entropy` ≈ full entropy** (known) → keep only as a control, do not headline it.
- **Localization heuristics** (`is_compute_tok`, answer-span detection) → audit on a sample;
  report sensitivity.
- **Statistical power** → n≈500, multiple sizes/families, bootstrap CIs; treat n=200/3-point
  results as preliminary.
- **Single decoding mode** (greedy) → optionally a `--sample` robustness check.

## 9. Open decisions

1. Add 7B locally (tight on 16 GB) vs offload to the A16/JupyterHub for the larger models?
2. Second family: Llama-3.2 (clean small/large pair) vs Qwen3 (newer, same vendor)?
3. Second task: MATH (harder, richer calc tokens) vs GSM-Plus (closer to GSM8K)?
4. Scope: is this a standalone short paper ("token-role-localized single-pass confidence") or a
   section of the broader stability/XAI dissertation work?

---

## References

- Kuhn et al. 2023; Farquhar et al. 2024, *Nature* — Semantic entropy / detecting hallucinations.
- Wang et al. 2023 — Self-consistency. (arXiv:2203.11171)
- Guo 2025 — Measuring Reasoning Utility via Conditional Entropy Reduction. (arXiv:2508.20395)
- Entropy Trajectory Shape Predicts LLM Reasoning Reliability. (arXiv:2603.18940)
- Uncertainty Under the Curve — Entropy Area Score. (arXiv:2508.20384)
- TECP: Token-Entropy Conformal Prediction. (MDPI Mathematics 13(20):3351)
- Semantic Entropy Probes. (arXiv:2406.15927)
- Just Ask for Calibration. (arXiv:2305.14975)
- Confidence Before Answering. (arXiv:2603.05881)
- Attention Head Entropy Predicts Answer Correctness. (arXiv:2602.13699)
- On the Entropy Calibration of Language Models. (arXiv:2511.11966)
- Scaling Laws in the Tiny Regime. (arXiv:2603.07365)
