#!/usr/bin/env python3
"""
Matrix-native correctness model
=================================
Fits the primary v3 model -- statsmodels Logit on the trajectory features from
`matrix_features.py` -- and evaluates it with grouped cross-validation
(grouped by `problem_id`, so no fold sees both a train and a test row from the
same underlying question). A naive row-shuffled split would let the model
partly learn "this problem is usually right" instead of a confidence signal --
the same leakage risk Experiment_Design_HighDim_Stability.md flags generically
for a different context, applicable here too.

statsmodels only (Patrick's open-question #5 answer: keep sklearn/xgboost out
for now, maybe add xgboost later). The grouped k-fold splitter below is
hand-rolled for exactly that reason -- it's index bookkeeping, not something
that needs a library.

Usage:
    uv run python fit_confidence_model.py --run-dir results/one_pass/<run_id>

Writes `matrix_model_report.json` into the run directory and prints a
comparison against the existing scalar-metric AUROC table already in that
run's report.json (open question #7: report alongside, not replace).
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from matrix_features import build_feature_frame
from one_pass_confidence import auroc  # reuse the exact same AUROC implementation


def group_kfold_indices(groups, n_splits=5, seed=0):
    """Deterministic grouped K-fold split: every row from the same group lands
    in the same fold. Returns a list of (train_idx, test_idx) numpy arrays.
    Pure numpy -- avoids adding scikit-learn for one function."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(uniq))
    fold_of_group = {g: i % n_splits for g, i in zip(uniq[order], range(len(uniq)))}
    fold_id = np.array([fold_of_group[g] for g in groups])
    splits = []
    for f in range(n_splits):
        test_idx = np.where(fold_id == f)[0]
        train_idx = np.where(fold_id != f)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        splits.append((train_idx, test_idx))
    return splits


def fit_and_evaluate(df, feature_cols=None, label_col="correct",
                      group_col="problem_id", n_splits=5, seed=0):
    """Grouped-CV out-of-fold AUROC for a statsmodels Logit model on
    `feature_cols`. Missing values are median-imputed per fold (fit on the
    train split only, to avoid leakage) since Logit can't handle NaNs
    directly, and zero-variance columns are dropped per fold."""
    import statsmodels.api as sm

    if feature_cols is None:
        feature_cols = [c for c in df.columns
                         if c not in (label_col, group_col, "sample_index")]

    y = df[label_col].astype(int).values
    groups = df[group_col].values
    splits = group_kfold_indices(groups, n_splits=n_splits, seed=seed)

    oof_pred = np.full(len(df), np.nan)
    coefs_per_fold = []
    n_folds_fit = 0
    for train_idx, test_idx in splits:
        X_train = df.iloc[train_idx][feature_cols].copy()
        X_test = df.iloc[test_idx][feature_cols].copy()
        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_test = X_test.fillna(medians)

        keep = [c for c in feature_cols if X_train[c].std() > 1e-8]
        if not keep:
            continue
        X_train, X_test = X_train[keep], X_test[keep]

        X_train_c = sm.add_constant(X_train, has_constant="add")
        X_test_c = sm.add_constant(X_test, has_constant="add")
        X_test_c = X_test_c.reindex(columns=X_train_c.columns, fill_value=0.0)

        y_train = y[train_idx]
        if len(np.unique(y_train)) < 2:
            continue  # can't fit Logit on a single class in this fold

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fitted = sm.Logit(y_train, X_train_c).fit(disp=0, maxiter=200)
                params, predict_fn = fitted.params, fitted.predict
            except Exception:
                # Unregularized MLE can diverge under (near-)complete
                # separation -- plausible with engineered features on small,
                # grouped folds (hit this exact failure with a clean
                # synthetic signal during testing: LinAlgError on a singular
                # Hessian). Fall back to a lightly ridge-regularized fit,
                # which stays numerically stable under separation, rather
                # than letting one bad fold crash the whole run.
                fitted = sm.Logit(y_train, X_train_c).fit_regularized(
                    alpha=1.0, L1_wt=0.0, disp=0, maxiter=200)
                params, predict_fn = fitted.params, fitted.predict
        oof_pred[test_idx] = predict_fn(X_test_c)
        coefs_per_fold.append({k: float(v) for k, v in params.to_dict().items()})
        n_folds_fit += 1

    mask = ~np.isnan(oof_pred)
    a = auroc(oof_pred[mask].tolist(), y[mask].tolist()) if mask.sum() >= 4 else None
    return {
        "n_rows": int(len(df)), "n_scored": int(mask.sum()),
        "n_groups": int(len(np.unique(groups))), "n_folds_fit": n_folds_fit,
        "feature_cols": feature_cols,
        "auroc_oof": None if a is None else round(a, 4),
        "coefs_per_fold": coefs_per_fold,
        # Row-aligned OOF predictions + labels/groups, so downstream plotting
        # (ROC, reliability) can reuse the exact CV predictions instead of
        # refitting -- rows where no fold scored stay None.
        "oof_pred": [None if np.isnan(p) else round(float(p), 6) for p in oof_pred],
        "labels": [int(v) for v in y],
        "groups": [int(g) for g in groups],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="results/one_pass/<run_id> directory containing topk_matrix.npz")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    npz_path = run_dir / "topk_matrix.npz"
    if not npz_path.exists():
        raise SystemExit(f"{npz_path} not found -- re-run one_pass_confidence.py with --dump-topk 10")

    df = build_feature_frame(npz_path)
    if df.empty:
        raise SystemExit(f"no usable rows in {npz_path} (all lengths were 0?)")

    result = fit_and_evaluate(df, n_splits=args.n_splits, seed=args.seed)

    out_path = run_dir / "matrix_model_report.json"
    out_path.write_text(json.dumps(result, indent=2))

    print(f"\n==== matrix-native model (grouped {args.n_splits}-fold CV by problem_id) ====")
    print(f"rows={result['n_rows']} scored={result['n_scored']} "
          f"groups={result['n_groups']} folds_fit={result['n_folds_fit']}")
    print(f"AUROC (out-of-fold) = {result['auroc_oof']}")

    report_path = run_dir / "report.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        print("\n---- comparison against existing scalar-metric AUROCs (this run) ----")
        rows = sorted(
            existing.get("auroc", {}).items(),
            key=lambda kv: (kv[1] is None, -(kv[1] or 0)))
        for name, a in rows:
            print(f"{name:<18}{a}")
        print(f"{'matrix_model':<18}{result['auroc_oof']}   <- new, this script")
    else:
        print(f"\n(no report.json in {run_dir} to compare against)")

    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
