#!/usr/bin/env python3
"""
Visualization suite for the sampled_v3 matrix-confidence analysis
==================================================================
Figures relating the (N, Lmax, K) top-k probability matrices from
`one_pass_confidence.py --dump-topk` to answer correctness, for the
20260716 sampled_v3 runs (and any future run with the same schema).

Five figure groups (Experiment_Plan_v3 follow-on, signed off 2026-07-20):
  1. Mean top-1-prob trajectory vs. normalized step, correct vs. incorrect,
     with bootstrap CI bands, one panel per run.
  2. Feature distributions by correctness (num_rollvar, ans_rollvar,
     full_autocorr1, length) -- the features doing the work in
     fit_confidence_model.py.
  3. AUROC comparison: existing scalar basket (report.json) vs. the
     matrix-native model (matrix_model_report.json), per run.
  4. Example top-k heatmaps: one correct vs. one incorrect generation,
     matched on length, per run.
  5. ROC + reliability curves from the grouped-CV out-of-fold predictions
     stored in matrix_model_report.json (requires the oof_pred field --
     re-run fit_confidence_model.py if missing).

Trajectories are compared on a NORMALIZED step axis (fraction of each run's
own length) because raw-position averaging conflates trajectory shape with
the length-correctness confound already treated as an explicit covariate in
matrix_features.py.

Pure numpy/pandas/matplotlib -- no torch, same convention as
matrix_features.py.

Usage:
    uv run python visualize_matrix_analysis.py \
        --run-dir results/one_pass/<run_id> [--run-dir ...] \
        [--out-dir results/figures/sampled_v3] [--features-csv <cached.csv>]

If --features-csv is omitted the features are recomputed from
topk_matrix.npz (slow: ~1 min per 500-row run, ADF dominates).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_OK, C_BAD = "#2b8a3e", "#c92a2a"          # correct / incorrect
FEATURES_TO_PLOT = ["num_rollvar", "ans_rollvar", "full_autocorr1", "length"]


def short_run_name(run_dir):
    m = re.search(r"Qwen2\.5-([\d.]+B)", str(run_dir))
    return m.group(1) if m else Path(run_dir).name[:20]


def load_npz(run_dir):
    d = np.load(Path(run_dir) / "topk_matrix.npz")
    return d


# ---------------------------------------------------------------- figure 1
def fig_trajectories(runs, out_dir, n_grid=50, n_boot=300, seed=0):
    """Mean top-1 prob over normalized position, correct vs incorrect."""
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.2),
                             squeeze=False, sharey=True)
    rng = np.random.RandomState(seed)
    grid = np.linspace(0.0, 1.0, n_grid)
    for ax, run_dir in zip(axes[0], runs):
        d = load_npz(run_dir)
        top1, lengths, correct = d["top_probs"][:, :, 0], d["lengths"], d["correct"]
        curves = {True: [], False: []}
        for i in range(len(lengths)):
            L = int(lengths[i])
            if L < 4:
                continue
            x = np.arange(L) / (L - 1)
            curves[bool(correct[i])].append(np.interp(grid, x, top1[i, :L]))
        for flag, color, label in ((True, C_OK, "correct"),
                                   (False, C_BAD, "incorrect")):
            arr = np.vstack(curves[flag])
            mean = arr.mean(axis=0)
            boots = np.vstack([
                arr[rng.randint(0, len(arr), len(arr))].mean(axis=0)
                for _ in range(n_boot)])
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            ax.plot(grid, mean, color=color, label=f"{label} (n={len(arr)})")
            ax.fill_between(grid, lo, hi, color=color, alpha=0.18, lw=0)
        ax.set_title(f"Qwen2.5-{short_run_name(run_dir)} sampled_v3")
        ax.set_xlabel("normalized step (fraction of generation)")
        ax.legend(loc="lower left", frameon=False)
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("top-1 probability")
    fig.suptitle("Top-1 confidence trajectory by correctness (95% bootstrap CI)")
    fig.tight_layout()
    p = out_dir / "fig1_trajectories.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- figure 2
def fig_feature_distributions(runs, feature_frames, out_dir):
    feats = FEATURES_TO_PLOT
    fig, axes = plt.subplots(len(runs), len(feats),
                             figsize=(3.4 * len(feats), 3.2 * len(runs)),
                             squeeze=False)
    for r, (run_dir, df) in enumerate(zip(runs, feature_frames)):
        for c, feat in enumerate(feats):
            ax = axes[r][c]
            groups = [df.loc[df["correct"] == flag, feat].dropna()
                      for flag in (True, False)]
            bp = ax.boxplot(groups, tick_labels=["correct", "incorrect"],
                            showfliers=False, patch_artist=True, widths=0.55)
            for patch, color in zip(bp["boxes"], (C_OK, C_BAD)):
                patch.set_facecolor(color)
                patch.set_alpha(0.45)
            for med in bp["medians"]:
                med.set_color("black")
            if feat.endswith("rollvar"):
                ax.set_yscale("log")
            ax.set_title(f"{short_run_name(run_dir)}: {feat}", fontsize=10)
            ax.grid(alpha=0.25, axis="y")
    fig.suptitle("Trajectory features by correctness")
    fig.tight_layout()
    p = out_dir / "fig2_feature_distributions.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- figure 3
def fig_auroc_comparison(runs, out_dir):
    fig, axes = plt.subplots(1, len(runs), figsize=(6.4 * len(runs), 4.8),
                             squeeze=False)
    for ax, run_dir in zip(axes[0], runs):
        run_dir = Path(run_dir)
        scalar = json.loads((run_dir / "report.json").read_text())["auroc"]
        mm = json.loads((run_dir / "matrix_model_report.json").read_text())
        items = sorted(scalar.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items] + ["matrix_model"]
        vals = [v for _, v in items] + [mm["auroc_oof"]]
        colors = ["#868e96"] * len(items) + ["#1971c2"]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0.5, max(vals) + 0.05)
        ax.axvline(0.5, color="black", lw=0.8, ls=":")
        ax.set_xlabel("AUROC (matrix model: grouped-CV out-of-fold)")
        ax.set_title(f"Qwen2.5-{short_run_name(run_dir)}")
        for i, v in enumerate(vals):
            ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=7)
        ax.grid(alpha=0.25, axis="x")
    fig.suptitle("Scalar metric basket vs. matrix-native model")
    fig.tight_layout()
    p = out_dir / "fig3_auroc_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- figure 4
def fig_example_heatmaps(runs, out_dir, max_steps=250, seed=0):
    """One correct vs one incorrect generation per run, matched on length
    (closest incorrect run to the median-length correct run)."""
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(len(runs), 2, figsize=(13, 3.1 * len(runs)),
                             squeeze=False)
    for r, run_dir in enumerate(runs):
        d = load_npz(run_dir)
        top, lengths, correct = d["top_probs"], d["lengths"], d["correct"]
        ok_idx = np.where(correct & (lengths >= 30))[0]
        bad_idx = np.where(~correct & (lengths >= 30))[0]
        i_ok = ok_idx[np.argsort(np.abs(lengths[ok_idx]
                                        - np.median(lengths[ok_idx])))[0]]
        i_bad = bad_idx[np.argmin(np.abs(lengths[bad_idx] - lengths[i_ok]))]
        for c, (idx, label) in enumerate(((i_ok, "correct"),
                                          (i_bad, "incorrect"))):
            ax = axes[r][c]
            L = min(int(lengths[idx]), max_steps)
            m = top[idx, :L, :].T  # (K, L)
            im = ax.imshow(m, aspect="auto", cmap="viridis", vmin=0, vmax=1,
                           interpolation="nearest")
            ax.set_title(f"{short_run_name(run_dir)} — {label} "
                         f"(row {idx}, L={int(lengths[idx])})", fontsize=10)
            ax.set_ylabel("top-k rank")
            if r == len(runs) - 1:
                ax.set_xlabel("step")
        fig.colorbar(im, ax=axes[r], shrink=0.85, label="probability")
    fig.suptitle("Example top-k probability matrices (length-matched pair per run)")
    fig.subplots_adjust(hspace=0.45)
    p = out_dir / "fig4_example_heatmaps.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


# ---------------------------------------------------------------- figure 5
def fig_roc_reliability(runs, out_dir, n_bins=10):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax_roc, ax_rel = axes
    for run_dir, color in zip(runs, ("#1971c2", "#e8590c")):
        mm = json.loads((Path(run_dir) / "matrix_model_report.json").read_text())
        if "oof_pred" not in mm:
            raise SystemExit(f"{run_dir}: matrix_model_report.json has no "
                             "oof_pred — re-run fit_confidence_model.py first")
        pairs = [(p, y) for p, y in zip(mm["oof_pred"], mm["labels"])
                 if p is not None]
        pred = np.array([p for p, _ in pairs])
        y = np.array([l for _, l in pairs])
        # ROC
        order = np.argsort(-pred)
        tps = np.cumsum(y[order])
        fps = np.cumsum(1 - y[order])
        tpr = np.concatenate([[0], tps / y.sum()])
        fpr = np.concatenate([[0], fps / (1 - y).sum()])
        lbl = f"{short_run_name(run_dir)} (AUROC {mm['auroc_oof']:.3f})"
        ax_roc.plot(fpr, tpr, color=color, label=lbl)
        # Reliability
        bins = np.linspace(0, 1, n_bins + 1)
        which = np.clip(np.digitize(pred, bins) - 1, 0, n_bins - 1)
        xs, ys, ns = [], [], []
        for b in range(n_bins):
            m = which == b
            if m.sum() >= 5:
                xs.append(pred[m].mean())
                ys.append(y[m].mean())
                ns.append(m.sum())
        ax_rel.plot(xs, ys, "o-", color=color,
                    label=f"{short_run_name(run_dir)} "
                          f"(base rate {y.mean():.2f})")
    ax_roc.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax_roc.set_xlabel("false positive rate")
    ax_roc.set_ylabel("true positive rate")
    ax_roc.set_title("ROC — matrix model, grouped-CV OOF")
    ax_roc.legend(frameon=False)
    ax_roc.grid(alpha=0.25)
    ax_rel.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax_rel.set_xlabel("predicted P(correct)")
    ax_rel.set_ylabel("empirical P(correct)")
    ax_rel.set_title(f"Reliability ({n_bins} bins, bins with n>=5)")
    ax_rel.legend(frameon=False)
    ax_rel.grid(alpha=0.25)
    fig.tight_layout()
    p = out_dir / "fig5_roc_reliability.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", required=True,
                    help="results/one_pass/<run_id>; repeatable")
    ap.add_argument("--out-dir", default="results/figures/sampled_v3")
    ap.add_argument("--features-csv", action="append", default=None,
                    help="cached build_feature_frame() CSV, one per --run-dir "
                         "in the same order (skips slow ADF recompute)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    if args.features_csv:
        assert len(args.features_csv) == len(args.run_dir), \
            "--features-csv count must match --run-dir count"
        frames = [pd.read_csv(p) for p in args.features_csv]
    else:
        from matrix_features import build_feature_frame
        frames = [build_feature_frame(Path(rd) / "topk_matrix.npz")
                  for rd in args.run_dir]

    written = [
        fig_trajectories(args.run_dir, out_dir),
        fig_feature_distributions(args.run_dir, frames, out_dir),
        fig_auroc_comparison(args.run_dir, out_dir),
        fig_example_heatmaps(args.run_dir, out_dir),
        fig_roc_reliability(args.run_dir, out_dir),
    ]
    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
