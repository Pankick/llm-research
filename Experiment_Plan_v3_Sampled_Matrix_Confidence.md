# Experiment Plan v3 — Sampled, Matrix-Native Confidence–Correctness Modeling

**Status:** Draft — needs sign-off before any code changes.
**Supersedes:** an earlier PRD I wrote in the "Neural Network Model Study" project, which was based on stale/incorrect project memory describing a six-file pipeline that does not exist in this repo. Disregard that document.
**Builds on (does not replace):** `one_pass_confidence.py`, `METRICS.md`, `Experiment_Plan_v2_TokenRole_Confidence.md` (active plan, real n=200 results across Qwen2.5 0.5B/1.5B/3B), `Results_TopK_Entropy.md` (null result that rules out a specific dead end — see §3).

---

## 1. Problem

Your four asks, mapped onto what's actually already here:

1. **Top-10 token-prob × output-length matrix per run.** Already implemented — `one_pass_confidence.py --dump-topk 10` writes `topk_matrix.npz` with `top_probs[N, Lmax, 10]`, `top_ids`, `is_num`/`is_ans` role masks, `lengths`, `correct`, `gold`. It has just never been invoked for any stored run (no `topk_matrix.npz` exists under `results/one_pass/*`). This is a matter of running it, not building it.
2. **Relate the matrix to correctness.** Substantially already done, but at the level of hand-designed scalar summaries (`mean_entropy`, `num_entropy`, `ans_top1`, etc.) scored one at a time via AUROC — not from the raw matrix/trajectory itself. v2's whole thesis (token-role locus) lives here, with real preliminary numbers.
3. **Train a timeseries/ML model on the matrix to predict correctness/confidence.** Not built. Everything so far is single-metric AUROC ranking, not a fitted model consuming the sequence. This is the actual new piece.
4. **Allow random sampling, keep it reproducible.** Not built. Every stored result is greedy (`do_sample=False`); v2 §8 lists "single decoding mode (greedy)... optionally a `--sample` robustness check" as an open validity threat, never executed. `recursive_distribution_probe.py` has a sampling code path but no seeding at all.

## 2. Success Criteria

- A `--sample` mode in the pipeline producing K stochastic generations per item, each with a logged, individually-derived seed, and a rerun-with-same-seeds check that reproduces identical token sequences (validating reproducibility survives sampling — not just claiming it).
- `topk_matrix.npz` populated for the new sampled runs (reusing the existing `--dump-topk` code path).
- A documented set of matrix-derived time-series features (per run), distinct from and complementary to the existing scalar basket in `METRICS.md`.
- A fitted model predicting `correct` from those features, evaluated with cross-validation grouped by problem (not naive row-shuffled k-fold), reported head-to-head against the existing v2 scalar-metric AUROCs (0.55–0.76 range currently) — so it's clear whether the matrix-native model adds anything over the hand-picked metrics already in hand.

## 3. Scope

**In scope**
- Reuse an existing exported panel — `gsm_symbolic_main.jsonl` (used in all three current `n200`/`topk`-tagged runs) unless you'd rather use `gsm_symbolic_p1.jsonl`. Confirm which (§8.2).
- Extend `one_pass_confidence.py` (not rewrite): add `--sample`, `--temperature`, `--top-p`, `--n-samples-per-item`, and a deterministic per-run seeding scheme (§5.2).
- Turn on `--dump-topk 10` for these runs — already-built code path, no new code needed for the matrix itself.
- New: a feature-engineering step that turns each run's `(L, 10)` matrix (plus its `is_num`/`is_ans` masks, already computed) into time-series descriptors (§5.3).
- New: a fitted classifier (`correct` ~ features), evaluated with group-aware CV.
- Extend the existing AUROC/ECE harness (`evaluate()` in `one_pass_confidence.py`) to also score the new features, so results sit in the same table as the existing v2 numbers — apples to apples.
- A reproducibility validation step (rerun subset, diff token sequences) as an actual pipeline step, not a claim.

**Out of scope**
- Cross-session drift/stationarity tracking (`Experiment_Design_HighDim_Stability.md`'s Tiers A–D) — that document tracks distributions **across repeated sessions with interventions**; this experiment is about the **within-generation** token-position axis. Different question, not part of this plan.
- New model sizes/families beyond what you confirm in §8.1.
- Second dataset (MATH / GSM-Plus) — that's a later v2 milestone (§7 item 5 in the v2 doc), not this one.
- Deep sequence models (LSTM / 1D-CNN over the raw matrix) as the default — offered only as an explicit stretch goal (§8.6), because `Results_TopK_Entropy.md` already showed that shape-of-the-head signal is close to nil once you're at top-1 ≈ 0.9–1.0; a black-box model over an already near-one-hot distribution is likely to just re-derive `mean_entropy` less legibly. Simple, interpretable TS descriptors on top of the already-validated role split (`num`/`ans`) are the better bet.

## 4. Constraints

- **Environment:** Mac M4, MPS, bf16 (per `README.md`). MPS reproducibility under sampling is not guaranteed the way greedy determinism is — `Experiment_Design_HighDim_Stability.md` §2 already flags MPS FP jitter as a noise floor to characterize, and that concern applies more sharply once `do_sample=True` reintroduces `torch.multinomial`. The rerun-diff validation (§2 success criteria) is how we find out empirically rather than assume it.
- **No scikit-learn/xgboost in `pyproject.toml` today.** `statsmodels` (already a dependency) has `Logit`/`GLM`, which covers an interpretable logistic-regression baseline with zero new dependencies. Gradient-boosted trees would require `uv add scikit-learn` or `xgboost` — a real but low-stakes environment change; flagged as a decision (§8.5), not assumed.
- **Compute cost:** sampling K times per item multiplies generation cost vs. the existing 1-pass-per-item greedy runs (200 items × 1 pass each). Item-count × K needs to fit a reasonable M4 session (§8.3).
- **Near-one-hot distributions.** Per `Results_TopK_Entropy.md`, top-1 prob is already ≈0.9–1.0 at most steps for this model family — any new matrix-native feature should be designed with this in mind, or it will just rediscover `mean_entropy`/`num_entropy` under a new name.

## 5. Design

### 5.1 What's reused as-is
`top_probs[N, Lmax, 10]`, `top_ids[N, Lmax, 10]`, `is_num[N, Lmax]`, `is_ans[N, Lmax]`, `lengths[N]`, `correct[N]`, `gold[N]`, `pred[N]` — the exact schema `save_topk_npz` already writes. No schema changes.

### 5.2 Sampling + reproducibility
- Add `do_sample=True`, `temperature`, `top_p` as CLI args to `run_one_problem`'s `generate()` call (currently hardcoded `do_sample=False`).
- Per-run seed: `seed = stable_hash(experiment_seed, item_index, sample_index) mod 2**32`, one dedicated `torch.Generator(device=...)` per run passed to `generate(generator=...)` — not a single global `torch.manual_seed`, which would make runs order-dependent.
- Log `experiment_seed`, `seed`, `temperature`, `top_p` per row in `per_item.json` and in `run_meta.json`.
- Validation: rerun a small subset (e.g., 2 items × 5 samples) with identical seeds; assert identical `gen_ids`. Report the outcome (pass, or the specific divergence) rather than assuming it passes on MPS.

### 5.3 Matrix-native time-series features (new)
Per run, computed from the `(L, 10)` top-prob matrix and the existing `is_num`/`is_ans` masks — using `statsmodels`/`numpy`, already dependencies:
- Trend slope of top-1 prob over step index (OLS).
- Lag-1 autocorrelation of top-1 prob.
- Rolling variance of top-1 prob (window TBD, e.g. 5 steps).
- ADF test statistic on the top-1-prob sequence (stationarity within one run — same test already used cross-session in the stability-tests framing, applied here to the intra-run axis instead).
- Role-localized versions of the above restricted to `is_num`/`is_ans` steps, mirroring the existing `num_*`/`ans_*` scalar split so the new features are directly comparable to the existing basket.
- Sequence length `L` itself, included explicitly as a covariate/confound rather than silently — per your own v2 doc's finding that answer-position effects interact with depth (Entropy Trajectory Shape citation, §2 of v2).

### 5.4 Model
- Primary: logistic regression via `statsmodels.Logit` on the features from §5.3 (no new dependency).
- Evaluation: grouped k-fold CV by `problem_id` (not row-shuffled), since a naive split risks the model partly learning "this problem is usually right" rather than a confidence signal — the same leakage risk flagged generically in `Experiment_Design_HighDim_Stability.md` §11 for a different context, applicable here too. With ~200 distinct GSM-Symbolic items this is far less acute than it would be with a 10-item panel, but still worth doing properly.
- Report AUROC of the fitted model's predicted probability alongside the existing per-metric AUROC table (`mean_entropy` 0.60–0.73, `num_entropy` 0.61–0.76, `max_entropy` 0.65–0.72, etc., depending on model size) — so the comparison in §8.7 is concrete, not just directional.

### 5.5 Reuse of existing evaluation harness
`auroc()` and `ece()` in `one_pass_confidence.py` are metric-agnostic already — the new model's output score slots into `evaluate()` without modification, and the new run gets a `run_meta.json` entry in the same `runs_index.jsonl` as every prior run, for direct comparison.

## 6. Plan (phased, decision points flagged)

1. **Confirm scope inputs** (§8) — panel, model size(s), items × K, sampling params, model choice, stretch-goal call.
2. Add `--sample`/seeding to `one_pass_confidence.py`; build and run the reproducibility validation (§5.2) before trusting anything downstream.
3. Run the sampled panel with `--dump-topk 10` turned on.
4. Build the §5.3 feature extraction from `topk_matrix.npz`.
5. Fit + grouped-CV-evaluate the §5.4 model; compare against existing scalar-metric AUROCs.
6. **Decision point:** based on step 5's gap over the existing baseline, decide whether the stretch-goal sequence model (§8.6) is worth attempting at all.
7. Write up findings — where this sits relative to v2's RQ1–RQ4 framing.

## 7. Relation to the v2 plan's open items

This plan directly executes v2 §8's "optionally a `--sample` robustness check" (previously deferred) and adds the trained-model layer that v2's RQ4 gestures at ("does the best single-pass token-role metric match or beat published baselines") but v2 itself only answers via metric-vs-metric AUROC comparison, not a fitted model. It does not touch v2's still-open items 2 (7B/second family), 5 (second dataset), or 6 (position/role decomposition) — those stay exactly as scoped in the v2 doc.

## 8. Open Questions (need your input before I start building)

1. **Model size(s):** re-run sampled experiments on 1.5B only (interesting because it's the AUROC dip point in the existing results), or all three (0.5B/1.5B/3B) to keep the scale comparison intact?
2. **Panel:** `gsm_symbolic_main.jsonl` (matches the existing `n200`/`topk`-tagged runs) or `gsm_symbolic_p1.jsonl`?
3. **Items × samples-per-item (K):** e.g., 50 items × 10 samples (500 rows) vs. 200 items × 3 samples (600 rows) — a compute/statistical-power tradeoff on the M4.
4. **Sampling params:** no prior sampled run exists to match — propose temperature=0.8, top_p=0.95 as defaults unless you want something specific.
5. **Model choice:** `statsmodels.Logit` (no new dependency) as primary — confirmed, or do you want gradient-boosted trees badly enough to `uv add scikit-learn`/`xgboost`?
6. **Sequence-model stretch goal** (LSTM/1D-CNN on the raw matrix): in v1, or deferred pending how much the interpretable model beats the existing scalar baselines?
7. **Reporting:** matrix-native model alongside the existing scalar-metric table (recommended, consistent with how v2 already frames comparisons), or as a replacement?

---

Reply with answers (or "use your defaults") and I'll start on step 2 of the plan.
