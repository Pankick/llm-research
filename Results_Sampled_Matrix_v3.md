# Results — Sampled Matrix-Native Confidence Model (v3 steps 4–6)

**Date:** 2026-07-20 (updated with the 3B run). **Data:** three `sampled_v3` runs (Qwen2.5-0.5B / 1.5B / 3B-Instruct, gsm_symbolic_main, 100 items × 5 samples, T=0.8, top_p=0.95 — 1,500 `(L, 10)` matrices total; 20260716-090512 / 20260716-114456 / 20260720-140730). **Code:** `matrix_features.py` + `fit_confidence_model.py` (existing), `visualize_matrix_analysis.py` (new, this session). Figures in `results/figures/sampled_v3/`.

## Headline

The matrix-native model (statsmodels Logit on trajectory-shape features, grouped 5-fold CV by problem_id, out-of-fold AUROC) beats the scalar basket at the two smaller sizes but **the advantage disappears at 3B**:

| Run | Accuracy | Best scalar | Matrix model (OOF) | Gap |
|---|---|---|---|---|
| 0.5B, 100×5 sampled | 0.274 | num_entropy 0.763 | **0.777** | +0.014 |
| 1.5B, 100×5 sampled | 0.470 | mean_topk_mass 0.756 | **0.789** | +0.033 |
| 3B, 100×5 sampled | 0.808 | mean_topk_mass **0.771** | 0.746 | **−0.025** |

Ablations by size — this is where the 3B story is:

| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| full model (OOF) | 0.777 | 0.789 | 0.746 |
| without `length` | 0.739 | 0.759 | 0.616 |
| `length` only | 0.693 | 0.591 | **0.810** |
| curated (length + num_rollvar + full_autocorr1 + full_trend) | — | — | **0.819** |

**The 3B result is a class-imbalance / panel-too-easy artifact, not a real scale effect** (see the diagnosis section below). The −0.025 gap is within the AUROC noise floor (±0.044), and the apparent "length dominance" is a difficulty confound, not a confidence signal.

So the earlier "matrix model beats the basket" headline is **untested at 3B** — the GSM-Symbolic-main panel is too easy for the 3B model to give a fair comparison. It holds at 0.5B/1.5B; 3B is inconclusive and needs a harder or accuracy-matched panel.

## 3B diagnosis: too easy, not a scale reversal

Prompted by the question "is 3B just getting too many right?" — yes, on two levels:

- **Starved minority class.** 3B solves **65 of 100 problems 5/5** (0.5B: 6; 1.5B: 15). Only 96 incorrect samples remain across the whole run, giving an AUROC standard error of ≈±0.044. The −0.025 matrix-vs-scalar gap is well inside that — it is not a real reversal, just a noisy estimate on a starved negative class.
- **`length` at 3B is a difficulty confound, not confidence.** On the *contested* subset (problems with 1–4 of 5 correct, dropping the trivially-solved 5/5 and trivially-failed 0/5), length's single-feature AUROC **collapses 0.818 → 0.641**. Length was tracking problem hardness — short-easy problems are always right, long-hard ones always wrong, and at 80% accuracy hardness ≈ correctness. The "length becomes dominant at 3B" reading (in an earlier draft of this doc) was the confound, not a genuine signal. The shape features drop far less in relative terms (`num_rollvar` 0.664 → 0.567), so on genuinely contested items no feature is strong but they are comparable.
- **The wrong answers are not confident slips.** `num_rollvar` median is 3.4e-3 for correct samples vs ~6e-3 for incorrect. Wrong-on-easy-problems (6.27e-3) and wrong-on-hard-problems (6.02e-3) are nearly identical — even the "flukes" on otherwise-solved problems carry the same reduced-confidence signature. So the per-sample confidence signal is present at 3B; it is just underpowered and drowned by length's difficulty confound in the full-set model.

**Implication:** to make any scale claim, re-run 3B (and ideally all sizes) on a harder / accuracy-matched panel — GSM-Symbolic p1/p2 perturbations or MATH — targeting ~50% accuracy so the correct/incorrect split is balanced. The full-set 3B numbers below should be read as diagnostic, not as evidence about scale.

## Difficulty-matched comparison (contested-problem subsets, all three sizes)

Prompted by "can we subsample to ~50% correct for all three models?" First, the statistical caveat: **random class-balancing does not work** — AUROC is invariant to class balance in expectation, so undersampling 3B's correct class to 96/96 leaves the estimate unchanged (mean_topk_mass 0.771 → 0.770 over 200 balanced draws, only the CI widens). The estimate isn't the problem; the difficulty confound is.

The right "50%" is the **contested subset**: keep only problems the model gets 1–4 of 5 correct (drop trivially-solved 5/5 and trivially-failed 0/5). This naturally lands near 50% accuracy per size and removes the difficulty confound. Matrix model = grouped-CV OOF Logit on the 13 shape features; best scalar picked per subset:

| model | subset | n | acc | best scalar | matrix (shape) | length |
|---|---|---|---|---|---|---|
| 0.5B | full | 500 | 0.27 | num_entropy 0.763 | 0.777 | 0.717 |
| 0.5B | contested | 250 | 0.43 | num_entropy **0.721** | 0.679 | 0.648 |
| 1.5B | full | 500 | 0.47 | mean_topk_mass 0.756 | 0.789 | 0.626 |
| 1.5B | contested | 295 | 0.54 | num_entropy 0.718 | **0.759** | 0.517 |
| 3B | full | 500 | 0.81 | mean_topk_mass 0.771 | 0.746 | 0.818 |
| 3B | contested | 145 | 0.54 | num_entropy 0.597 | **0.643** | 0.641 |

Findings:

1. **`length` is a difficulty confound at every size, not just 3B.** On contested subsets it collapses everywhere: 0.717→0.648, 0.626→**0.517** (chance at 1.5B), 0.818→0.641. Every full-set model's length signal was mostly length proxying problem hardness. This supersedes the earlier "length becomes dominant at 3B" reading — length was never a confidence signal at any size.
2. **Difficulty-matched, the shape model beats the best scalar at 1.5B and 3B** (0.759 vs 0.718; 0.643 vs 0.597) and loses at 0.5B (0.679 vs 0.721). Cleaner than the full-set pattern, where 0.5B's matrix win was itself partly length-confounded.
3. **All AUROCs drop on contested data** (0.60–0.76 vs 0.75–0.79) because the easy problems that inflated every metric are gone. This is the honest selective-prediction operating point: "among genuinely uncertain problems, which samples come out right."
4. 3B contested is still small (145 samples / 29 problems, ~66 negatives) — the 0.643 vs 0.597 gap is directional, needs a paired bootstrap.

Merged per-sample feature+scalar frames saved to the outputs folder (`merged_05B/15B/3B.csv`) for the follow-up bootstrap.

## Original 3B ablation (full-set, now known to be confounded)

- full model 0.746 < length-only 0.810 < curated 4-feature 0.819 — the kitchen-sink Logit is dragged down by noisy `*_adf`/answer-span features under grouped CV. Real overfitting signature, but the "length-only 0.810" baseline it's compared against is itself the difficulty confound, so this ranking is not evidence about confidence features.

## What the matrix adds over the scalar basket

Single-feature AUROCs (all three runs; direction consistent — lower dispersion/autocorrelation → correct):

| feature | 0.5B | 1.5B | 3B |
|---|---|---|---|
| `num_rollvar` | 0.736 | 0.699 | 0.664 |
| `full_autocorr1` | 0.658 | 0.666 | 0.662 |
| `full_trend` | 0.611 | 0.606 | 0.706 |
| `length` | 0.717 | 0.626 | **0.818** |

- `num_rollvar` — lower rolling variance of top-1 prob on numeric tokens → correct. Strongest *shape* feature at 0.5B/1.5B; weakens monotonically with scale as the trajectories flatten out.
- `full_autocorr1` / `num_autocorr1` — lower lag-1 autocorrelation → correct. Correct runs look like stable noise around a high mean; incorrect runs drift smoothly. Roughly scale-invariant.
- `full_trend` — the one shape feature that *strengthens* at 3B (0.706): with the level saturated, a rising vs. flat late-trajectory slope becomes the residual discriminator.
- `ans_rollvar` — dead (all-NaN) before the 2026-07-20 fix; after the short-span fallback to plain variance it separates clearly (fig2) and lifted the smaller models +0.007 / +0.016.
- `*_adf` ≈ 0.54–0.57 — near-noise at every size; `ans_adf` stays structurally NaN (spans < 8 steps). These are the features dragging the full 3B model below its curated subset.

Trajectory picture (fig1, normalized step axis to avoid the length confound): at 0.5B/1.5B correct and incorrect runs start identically then diverge after ~20% of the generation — incorrect runs plateau ~0.86–0.88 top-1 while correct climb to ~0.90–0.95. **At 3B the two trajectories overlap almost entirely** (both ~0.90–0.95 throughout) — the confidence-level signal is gone and only length survives. The signal is mid-generation, not at the answer tokens, at all three sizes.

Calibration (fig5): OOF probabilities are usable but imperfect — 0.5B over-predicts in the top bins, 1.5B tracks the diagonal most closely, 3B is compressed into the high-probability range (base rate 0.81, so most bins sit above 0.6).

## Fixes made this session

- `matrix_features.py::rolling_variance_mean` — sequences shorter than the window now fall back to plain sample variance instead of NaN (revives `ans_rollvar`).
- `fit_confidence_model.py::fit_and_evaluate` — report now includes row-aligned `oof_pred`/`labels`/`groups` so plotting reuses the exact CV predictions instead of refitting.
- All three `matrix_model_report.json` files regenerated with the fixed features.

## Caveats

- The matrix-model advantage is +0.014 / +0.033 at 0.5B/1.5B; **3B is inconclusive** (−0.025, but within ±0.044 noise on 96 negatives, and confounded by panel easiness — see the 3B diagnosis). Do not report 3B as a scale reversal; report it as "panel too easy to test at this size, re-run on a harder panel." The clean cross-scale claim is not yet in hand.
- The full-model-underperforms-its-parts result at 3B (0.746 vs curated 0.819) says the feature set needs pruning, not expanding — `*_adf` and the answer-span features should probably be dropped, or the model regularized (L1) rather than the current fallback-only ridge. Worth re-running 0.5B/1.5B with the pruned set to confirm it doesn't cost anything there.
- 100 problems is the grouping unit — grouped CV is doing its job, but AUROC error bars at 100 groups are roughly ±0.02–0.03; the 1.5B gap is comfortably real, the 0.5B and 3B gaps are within noise of the best scalar. **A paired bootstrap over problems is needed before reporting any of these gaps as significant.**
- Sampled runs only; the greedy n=200 runs have no per-sample variation, so this comparison shouldn't be naively extended to them.

## Decision point (v3 plan step 6)

Reinforced by 3B: the interpretable model's gap over scalars is modest at best and negative at the largest size, so per `sequence_model.py`'s own criterion the LSTM/CNN stretch goal is **not justified** — a black-box sequence model is even less likely to help where the signal has collapsed to a single scalar (length). Cheaper, higher-value next steps: (1) prune the feature set to the ~4 that carry signal and re-fit all three sizes; (2) paired-bootstrap the matrix-vs-best-scalar gaps per size; (3) add `num_rollvar`/`full_trend` as standalone scalars to `evaluate()` so they're tracked every run. The scale-dependence itself (shape signal decays, length signal grows) is the most publishable finding here and lines up with the v2 non-monotonicity narrative.
