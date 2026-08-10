#!/usr/bin/env python3
"""
Sequence model over the raw top-k probability matrix -- PLACEHOLDER
======================================================================
Stretch goal from Experiment_Plan_v3_Sampled_Matrix_Confidence.md open
question #6: a model (e.g. a small 1D-CNN or LSTM) that consumes the raw
`(L, K)` top-k probability matrix directly, instead of the hand-engineered
trajectory descriptors in `matrix_features.py`.

Deliberately not implemented yet. Two reasons to hold off:

1. `Results_TopK_Entropy.md` already found that shape-of-the-head signals are
   close to redundant with plain entropy once distributions are this peaked
   (top-1 ~0.9-1.0 at most steps, corr >=0.995 between top-k variants and full
   entropy). A black-box sequence model over the same near-one-hot object is
   likely to rediscover `mean_entropy`/`num_entropy` less legibly, not find
   something new.
2. `fit_confidence_model.py`'s interpretable statsmodels.Logit model should be
   run first. If its AUROC is already close to the ceiling set by the existing
   scalar metrics (num_entropy / max_entropy, ~0.61-0.76 depending on model
   size in results/one_pass), a sequence model is very unlikely to be worth
   the added complexity and overfitting risk at this dataset size. If there's
   a real gap, that's the signal to come back and build this out.

When it's time to implement: keep it a small model (global pooling + 1-2
dense layers, heavy dropout) given the likely row count (~100-500 runs per
model size at the v3 default of 100 items x 5 samples), and reuse `torch`
(already a project dependency) rather than adding a new one.
"""


def fit_sequence_model(*args, **kwargs):
    raise NotImplementedError(
        "Stretch-goal placeholder -- see Experiment_Plan_v3_Sampled_Matrix_Confidence.md "
        "open question #6. Implement only after fit_confidence_model.py's statsmodels "
        "baseline is in and its AUROC gap (if any) vs. the existing scalar metrics in "
        "results/one_pass/*/report.json has been checked."
    )


if __name__ == "__main__":
    fit_sequence_model()
