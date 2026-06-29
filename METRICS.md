# One-Pass Confidence Metrics — Definitions

Every metric below is computed from a **single greedy generation** per problem, using
the per-step softmax distributions captured in that one pass (`output_logits=True`).
Definitions match `one_pass_confidence.py` exactly.

---

## 1. Setup and notation

For one problem the model generates tokens `y₁ … y_T` (T = `n_tokens`; a trailing EOS is
stripped, and generations that hit the `MAX_NEW_TOKENS` backstop are flagged `incomplete`
and excluded from analysis).

At generation step `t`:

- `ℓ_t ∈ ℝ^V` — raw logits over the full vocabulary (`V = 151,936` for Qwen2.5).
- `p_t = softmax(ℓ_t)` — the next-token distribution; `p_t(v)` is the probability of token `v`.
- `p_t^(1) ≥ p_t^(2) ≥ …` — the probabilities sorted in descending order.
- `y_t` — the realized (emitted) token. **Under greedy decoding `y_t = argmax_v p_t(v)`, so `p_t(y_t) = p_t^(1)`.**

### Per-step quantities

| symbol | name | formula |
|--------|------|---------|
| `H_t` | entropy (bits) | `H_t = − Σ_v p_t(v) · log₂ p_t(v)` |
| `c_t` | top-1 probability | `c_t = p_t^(1) = max_v p_t(v)` |
| `m_t` | margin | `m_t = p_t^(1) − p_t^(2)` |
| `M_t` | top-K mass (K = 10) | `M_t = Σ_{i=1}^{10} p_t^(i)` |
| `λ_t` | chosen-token log-prob (nats) | `λ_t = ln p_t(y_t)` (greedy ⇒ `= ln c_t`) |

Note the unit mismatch: entropy is in **bits** (`log₂`), the chosen-token log-prob is in
**nats** (`ln`). They are not directly comparable in magnitude.

### Token subsets (localizations)

Metrics are aggregated over one of three index sets:

- **All steps:** `{1, …, T}`.
- **Answer steps `A`:** the tokens that form the final numeric answer — the contiguous
  run of number-bearing tokens after the last `####` (or `\boxed{}`) marker; if no marker,
  the last numeric run in the text (`locate_answer_steps`).
- **Numeric/compute steps `N`:** steps whose decoded token contains a digit **or** is an
  arithmetic operator `{+ − * / = × ÷}` (`is_compute_tok`). These are where the model is
  actually producing numbers, away from near-deterministic LaTeX/formatting tokens.

---

## 2. The metric basket

Each metric reduces one generation to a scalar. **Orientation** = +1 if a larger value
means *more confident* (so it should be larger on correct answers), −1 otherwise. AUROC is
always computed on the orientation-adjusted score `orient · metric`.

| metric | localization | formula | orient | captures |
|--------|--------------|---------|:------:|----------|
| `mean_entropy` | all | `(1/T) Σ_t H_t` | − | average uncertainty over the generation |
| `max_entropy` | all | `max_t H_t` | − | the single most-uncertain step ("worst moment") |
| `mean_top1` | all | `(1/T) Σ_t c_t` | + | average commitment |
| `min_top1` | all | `min_t c_t` | + | weakest commitment (weakest-link) |
| `mean_margin` | all | `(1/T) Σ_t m_t` | + | average top-1 vs top-2 separation |
| `mean_topk_mass` | all | `(1/T) Σ_t M_t` | + | average mass concentrated in the top 10 |
| `seq_loglik_norm` | all | `(1/T) Σ_t λ_t = (1/T) Σ_t ln p_t(y_t)` | + | length-normalized sequence log-likelihood |
| `ans_entropy` | answer `A` | `(1/\|A\|) Σ_{t∈A} H_t` | − | uncertainty at the answer token(s) |
| `ans_top1` | answer `A` | `(1/\|A\|) Σ_{t∈A} c_t` | + | commitment at the answer token(s) |
| `ans_margin` | answer `A` | `(1/\|A\|) Σ_{t∈A} m_t` | + | margin at the answer token(s) |
| `num_entropy` | numeric `N` | `(1/\|N\|) Σ_{t∈N} H_t` | − | uncertainty where numbers are produced |
| `num_min_top1` | numeric `N` | `min_{t∈N} c_t` | + | weakest numeric commitment |
| `low_conf_frac` | all | `(1/T) · \|{ t : c_t < 0.5 }\|` | − | hesitation rate (fraction of low-confidence steps) |
| `trunc_entropy_10`, `trunc_entropy_20` | all | mean_t of `− Σ_{i≤k} p_t^(i) · log₂ p_t^(i)` (k=10, 20) | − | head's entropy contribution, ~151K tail dropped |
| `head_entropy_10`, `head_entropy_20` | all | mean_t of `− Σ_{i≤k} q_t^(i) · log₂ q_t^(i)`, `q_t^(i) = p_t^(i) / Σ_{j≤k} p_t^(j)` (k=10, 20) | − | spread among the top-k after renormalizing; range `[0, log₂ k]` |

Hyperparameters: top-K mass uses `K = 10` (`TOPK_MASS_K`); `low_conf_frac` uses the
threshold `c_t < 0.5`. Both are fixed constants, not tuned.

**Top-k entropy — two variants.** Both restrict entropy to the top-k tokens to avoid the
~151K near-zero tail (mostly MPS float jitter), but they answer different questions.
`trunc_entropy_k` keeps the raw top-k probabilities, so it is just full entropy with the
tail removed (`≤` full entropy) — it still reflects how much mass leaks below the head.
`head_entropy_k` first renormalizes the top-k to sum to 1, so it ignores head mass entirely
and measures only *how evenly the model splits among its top candidates* — it spikes when
the model is torn between a few options (e.g. 0.5/0.5 on two tokens → 1 bit) even if the
full entropy is low. For a peaked distribution `trunc_entropy_k ≈ entropy` while
`head_entropy_k` can be large; comparing them isolates "tail leakage" from "head competition."

Under greedy decoding `seq_loglik_norm = (1/T) Σ_t ln c_t`, i.e. the mean **log** of the
same `c_t` that `mean_top1` averages directly — related but not identical (mean-of-log vs
mean), and `seq_loglik_norm` is negative.

---

## 3. Labeling

- **Predicted answer:** `extract_answer(text)`, precedence `#### <num>` → `\boxed{…}` →
  last number in the text.
- **`correct`** = predicted answer equals the gold answer (numeric equality after
  normalization).
- **`incomplete`** = generation reached `MAX_NEW_TOKENS` without emitting EOS. These are
  excluded from every AUROC/ECE computation (so truncation is never scored as "wrong").
- **`n_usable`** = non-incomplete generations with a parseable answer.

---

## 4. Evaluation metrics

### Accuracy
`accuracy = n_correct / n_usable`.

### AUROC (selective prediction)
Let `s = orient · metric` (oriented so higher = more confident). With `n₊` correct and
`n₋` wrong answers,

```
AUROC = (1 / (n₊·n₋)) · Σ_{i∈correct} Σ_{j∈wrong} [ 1(s_i > s_j) + ½·1(s_i = s_j) ]
```

computed via the Mann–Whitney U statistic with tie-averaged ranks
(`AUROC = U / (n₊·n₋)`, `U = R₊ − n₊(n₊+1)/2`, `R₊` = sum of ranks of the correct class).

Interpretation: the probability that a randomly chosen **correct** answer is assigned
higher confidence than a randomly chosen **wrong** one. `0.5` = no better than chance;
`1.0` = perfect separation. Undefined (reported `null`) if only one class is present.

### ECE (Expected Calibration Error)
For metrics already in `[0,1]` read as `P(correct)` (`mean_top1`, `ans_top1`), partition
the confidences into `B = 10` equal-width bins. With bin `b` holding `n_b` items, mean
confidence `conf_b`, and empirical accuracy `acc_b`:

```
ECE = Σ_b (n_b / N) · | acc_b − conf_b |
```

Lower is better calibrated. Here `conf` is *token* confidence, not a trained correctness
probability, so ECE quantifies how far token confidence sits from accuracy — useful for
spotting overconfidence, not a calibrated risk score.

---

## 5. Caveats

- **`ans_top1` saturates** near 1.0 for capable models (it answers confidently whether
  right or wrong), making its AUROC tie-heavy and the mean correct−wrong gap tiny. A
  continuous **answer-span NLL** (`− Σ_{t∈A} ln p_t(y_t)`) is the recommended replacement
  when the saturated top-1 is uninformative.
- **Localization is heuristic:** `A` and `N` come from decoded-token string matching, not
  gold token alignment; robust for GSM-style integer answers, but worth auditing on other
  formats.
- **Greedy only:** all definitions assume a single deterministic decode. Under sampling,
  `y_t ≠ argmax` and `seq_loglik_norm` would diverge from `mean log c_t`.

*(For the higher-dimensional distribution-valued metrics — divergence-to-reference, JSD/
Hellinger/sliced-Wasserstein, FPCA, changepoint scores — see
`Experiment_Design_HighDim_Stability.md`. Those are not part of this one-pass basket.)*
