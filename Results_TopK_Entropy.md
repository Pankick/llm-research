# Results — Top-k Entropy Variants (null result)

**Experiment:** does restricting next-token entropy to the top-10 / top-20 of the distribution
(instead of all ~152K tokens) give a cleaner correctness signal? Two variants per cutoff:

- `trunc_entropy_k` — head's contribution to full Shannon entropy, tail dropped: `−Σ_{i≤k} p₍ᵢ₎ log₂ p₍ᵢ₎`.
- `head_entropy_k` — entropy of the top-k **after renormalizing** to sum to 1 (head competition), range `[0, log₂ k]`.

**Runs** (GSM-Symbolic main, n=200, single greedy pass, `--tag topk`):
`20260629-093445` (0.5B), `20260629-102512` (1.5B), `20260629-122004` (3B). Accuracies
(0.389 / 0.595 / 0.805) match the earlier `main200` runs exactly — greedy is deterministic,
so this also reconfirms reproducibility.

---

## Headline finding

**Neither top-k entropy variant helps. Both are near-identical to full-vocabulary entropy, at
every model size.** Restricting or renormalizing the head changes essentially nothing, because
the distributions are already so peaked (top-1 ≈ 0.9–1.0) that the head *is* the whole
distribution and renormalization is a near-no-op.

## AUROC [95% CI] by model

| metric | 0.5B | 1.5B | 3B |
|--------|------|------|----|
| `mean_entropy` (full) | 0.728 [0.65,0.80] | 0.605 [0.52,0.68] | 0.667 [0.56,0.77] |
| `num_entropy` (numeric tokens) | **0.761** [0.69,0.82] | 0.610 [0.53,0.69] | 0.616 [0.51,0.72] |
| `max_entropy` (weakest step) | 0.729 [0.65,0.80] | **0.653** [0.57,0.73] | **0.724** [0.62,0.82] |
| `trunc_entropy_10` | 0.722 [0.65,0.79] | 0.597 [0.52,0.68] | 0.660 [0.55,0.77] |
| `trunc_entropy_20` | 0.724 [0.65,0.80] | 0.600 [0.52,0.68] | 0.663 [0.56,0.76] |
| `head_entropy_10` | 0.721 [0.65,0.79] | 0.597 [0.51,0.67] | 0.661 [0.55,0.76] |
| `head_entropy_20` | 0.724 [0.65,0.79] | 0.600 [0.52,0.68] | 0.664 [0.56,0.76] |

All four top-k variants land within ~0.005 of `mean_entropy` for every model — well inside the
CIs. None beats `num_entropy` (small models) or `max_entropy` (larger models).

## Why: the head is the whole distribution

Per-item Pearson correlation of each variant with full `mean_entropy`, and the metric means:

| model | variant | corr vs full | variant mean | full mean |
|-------|---------|:---:|:---:|:---:|
| 0.5B | trunc_20 | +0.998 | 0.341 | 0.359 |
| 0.5B | head_20 | +0.998 | 0.342 | 0.359 |
| 1.5B | trunc_20 | +0.999 | 0.384 | 0.397 |
| 1.5B | head_20 | +0.999 | 0.384 | 0.397 |
| 3B | trunc_20 | +0.999 | 0.281 | 0.286 |
| 3B | head_20 | +0.999 | 0.281 | 0.286 |

(`*_10` variants are virtually identical, corr 0.995–0.998.) Correlations of 0.995–0.999 and
near-equal means mean these are the *same* signal as full entropy, just measured on the head.

Two mechanisms, both driven by extreme peakedness:

- **Truncated ≈ full** because the ~151K-token tail carries almost no probability mass, so its
  entropy contribution is negligible. This empirically reproduces the published result that
  truncated entropy correlates ~0.999 with exact entropy at k=20.
- **Renormalized head ≈ full** because top-k mass is already ≈ 1.0 (top-1 alone is ~0.9–1.0),
  so dividing by it is nearly the identity. The "competition among top candidates" hypothesis
  fails simply because there is almost no competition — the model is near-one-hot at most steps.

## Implications for the plan

1. **Drop the top-k entropy direction.** It adds no discriminative power and is redundant with
   `mean_entropy`. Keep `trunc_entropy_*` only as a documented control (it demonstrates the tail
   is irrelevant); retire `head_entropy_*`.
2. The signal is **not in the shape of the head** — it is in *which tokens* you measure
   (`num_entropy`, the numeric-token locus, best for small models) and in the *worst step*
   (`max_entropy`, best for 1.5B/3B). This reinforces the v2 plan's token-role framing over any
   head-shape engineering.
3. This is a clean, citable **negative result** that also strengthens the novelty story: it
   rules out the obvious "just denoise the tail / renormalize the head" alternative, leaving
   token-role localization as the thing that actually moves AUROC.

## Caveats

n=200, single family, greedy decoding, GSM-Symbolic main only. The redundancy is so strong
(corr ≥ 0.995) that it is very unlikely to be an artifact, but the *ranking* of the surviving
metrics (`num` vs `max`) is still CI-overlapping and needs the larger panel + more model sizes
from the v2 plan to settle.
