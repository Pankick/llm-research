#!/usr/bin/env python3
"""
Matrix-native time-series features
===================================
Turns one run's (L, K) top-k next-token probability trajectory -- the exact
object `one_pass_confidence.py --dump-topk K` writes to `topk_matrix.npz` --
into a small set of per-run scalar features for the correctness model in
`fit_confidence_model.py`.

Deliberately NOT reproducing the top-k-entropy-variant direction that
`Results_TopK_Entropy.md` already showed is a dead end (truncated/renormalized
head entropy correlates >=0.995 with full entropy once distributions are this
peaked -- top-1 is already ~0.9-1.0 at most steps). These features instead
describe the SHAPE OF THE TRAJECTORY of the already-validated top-1 signal
over the step axis -- trend, autocorrelation, local variance, within-run
stationarity -- localized to the same num/ans token roles used throughout
METRICS.md, so results sit next to the existing scalar-metric table rather
than reinventing it.

Pure numpy/statsmodels/pandas -- no torch import, so this module (and its
descriptor functions) are unit-testable without a GPU or model weights, same
convention as the pure helpers in one_pass_confidence.py.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

# ---------------------------------------------------------------------------
# Per-sequence descriptors. Each takes a 1-D array and returns a float (NaN if
# undefined for that sequence -- callers must NaN-guard downstream, same
# convention as stability_tests-style code referenced in this repo's docs).
# ---------------------------------------------------------------------------
def trend_slope(x):
    """OLS slope of x against its step index. NaN if fewer than 3 points."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 3:
        return np.nan
    t = np.arange(n, dtype=np.float64)
    t_c = t - t.mean()
    denom = (t_c ** 2).sum()
    if denom == 0:
        return np.nan
    return float((t_c * (x - x.mean())).sum() / denom)


def lag1_autocorr(x):
    """Lag-1 autocorrelation. NaN if fewer than 3 points or zero variance."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 3:
        return np.nan
    x0, x1 = x[:-1], x[1:]
    if x0.std() == 0 or x1.std() == 0:
        return np.nan
    return float(np.corrcoef(x0, x1)[0, 1])


def rolling_variance_mean(x, window=5):
    """Mean of the rolling-variance series (window steps). For sequences
    shorter than the window (but >= 2 points), falls back to the plain sample
    variance of the whole span -- still a dispersion measure, on the same
    scale as a single window. Rationale: answer-token spans are typically
    shorter than 5 steps, which made `ans_rollvar` all-NaN (hence dead weight
    after median imputation) in the 20260716 sampled_v3 runs. NaN only if
    fewer than 2 points."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.nan
    if len(x) < window:
        return float(np.var(x, ddof=1))
    rv = pd.Series(x).rolling(window).var()
    return float(rv.dropna().mean()) if rv.notna().any() else np.nan


def adf_statistic(x):
    """ADF test statistic on x (within-run stationarity of the confidence
    trajectory -- the same test used cross-session in the stability-testing
    framing elsewhere in this repo, applied here to the intra-run step axis
    instead). NaN-guarded: constant or too-short series make `adfuller` raise
    or return degenerate output. Near-constant/near-periodic short series can
    also make the underlying regression ill-conditioned and return a
    numerically huge but meaningless statistic (observed empirically:
    ~-1e14 on a 20-point low-variance sequence) -- clip those to NaN too,
    rather than let a degenerate value poison a downstream model."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 8 or np.allclose(x, x[0]):
        return np.nan
    try:
        stat, *_ = adfuller(x, autolag="AIC")
        stat = float(stat)
    except Exception:
        return np.nan
    if not np.isfinite(stat) or abs(stat) > 1e4:
        return np.nan
    return stat


DESCRIPTORS = {
    "trend": trend_slope,
    "autocorr1": lag1_autocorr,
    "rollvar": rolling_variance_mean,
    "adf": adf_statistic,
}


# ---------------------------------------------------------------------------
# Per-run feature vector
# ---------------------------------------------------------------------------
def extract_run_features(top1_probs, is_num, is_ans, length):
    """top1_probs, is_num, is_ans: 1-D arrays of length >= `length` (padding
    beyond `length` is ignored). Returns a flat dict of scalar features: the
    four descriptors above computed on (a) the full trace, (b) the
    numeric/computation-token subsequence, (c) the answer-token subsequence --
    mirroring the num_*/ans_* localization already used in METRICS.md -- plus
    raw sequence length as an explicit covariate (per Experiment_Plan_v3
    §5.3, length is a confound to control for, not just another feature)."""
    top1_probs = np.asarray(top1_probs[:length], dtype=np.float64)
    is_num = np.asarray(is_num[:length], dtype=bool)
    is_ans = np.asarray(is_ans[:length], dtype=bool)

    feats = {"length": float(length)}
    subsets = {
        "full": top1_probs,
        "num": top1_probs[is_num] if is_num.any() else np.array([]),
        "ans": top1_probs[is_ans] if is_ans.any() else np.array([]),
    }
    for subset_name, seq in subsets.items():
        for desc_name, fn in DESCRIPTORS.items():
            feats[f"{subset_name}_{desc_name}"] = fn(seq) if len(seq) else np.nan
    return feats


def build_feature_frame(npz_path):
    """Load a topk_matrix.npz (from --dump-topk) and return a pandas
    DataFrame: one row per run, columns = extract_run_features(...) plus
    `correct`, `problem_id`, `sample_index` -- ready for
    fit_confidence_model.fit_and_evaluate()."""
    d = np.load(npz_path)
    top_probs = d["top_probs"]                    # (N, Lmax, K), descending per step
    is_num, is_ans = d["is_num"], d["is_ans"]      # (N, Lmax)
    lengths = d["lengths"]                          # (N,)
    correct = d["correct"]                          # (N,)
    problem_id = d["problem_id"] if "problem_id" in d.files else np.arange(len(lengths))
    sample_index = (d["sample_index"] if "sample_index" in d.files
                     else np.zeros(len(lengths), dtype=int))

    top1 = top_probs[:, :, 0]                       # (N, Lmax) -- top-1 prob at each step
    rows = []
    for i in range(len(lengths)):
        L = int(lengths[i])
        if L == 0:
            continue
        feats = extract_run_features(top1[i], is_num[i], is_ans[i], L)
        feats["correct"] = bool(correct[i])
        feats["problem_id"] = int(problem_id[i])
        feats["sample_index"] = int(sample_index[i])
        rows.append(feats)
    return pd.DataFrame(rows)
