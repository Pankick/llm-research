#!/usr/bin/env python3
"""
Driver: v3 sampled-matrix confidence experiment across model sizes
=====================================================================
Runs one_pass_confidence.py in --sample mode with a consistent panel/config
across some or all of the Qwen2.5 sizes already used in this repo's existing
greedy results (0.5B/1.5B/3B), then auto-fits fit_confidence_model.py on each
resulting run. This is the "flexible, rerun across sizes" piece from
Experiment_Plan_v3_Sampled_Matrix_Confidence.md open question #1.

Defaults match Patrick's answers to the plan's other open questions:
  - panel:              gsm_symbolic_main.jsonl                  (Q2)
  - items x samples:    100 x 5                                  (Q3)
  - sampling params:    temperature=0.8, top_p=0.95               (Q4, my default)

Usage:
    uv run python run_sampled_panel.py                    # all 3 sizes
    uv run python run_sampled_panel.py --sizes 1.5B        # just one
    uv run python run_sampled_panel.py --limit 50 --k 10   # override items x K
    uv run python run_sampled_panel.py --skip-model-fit    # generation only

Before trusting the results of a first run on a new (model, machine)
combination, run verify_reproducibility.py once for that combination.
"""

import argparse
import subprocess
from pathlib import Path

SIZE_TO_MODEL = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "3B":   "Qwen/Qwen2.5-3B-Instruct",
}
RESULTS_ROOT = Path("results/one_pass")


def latest_run_dir(model_short, tag):
    """Find the run directory just written for this model+tag (newest by mtime)."""
    candidates = sorted(
        (p for p in RESULTS_ROOT.iterdir()
         if p.is_dir() and model_short in p.name and (not tag or tag in p.name)),
        key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"no run directory found for {model_short} (tag={tag}) under {RESULTS_ROOT}")
    return candidates[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=list(SIZE_TO_MODEL),
                    choices=list(SIZE_TO_MODEL), help="which Qwen2.5 sizes to run")
    ap.add_argument("--jsonl", default="gsm_symbolic_main.jsonl")
    ap.add_argument("--limit", type=int, default=100, help="number of panel items")
    ap.add_argument("--k", type=int, default=5, help="samples per item")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--experiment-seed", type=int, default=0)
    ap.add_argument("--tag", default="sampled_v3")
    ap.add_argument("--skip-model-fit", action="store_true",
                    help="only run generation; don't auto-run fit_confidence_model.py")
    args = ap.parse_args()

    for size in args.sizes:
        model = SIZE_TO_MODEL[size]
        print(f"\n{'=' * 70}\n=== {size}  ({model}) ===\n{'=' * 70}")
        cmd = [
            "uv", "run", "python", "one_pass_confidence.py",
            "--model", model, "--jsonl", args.jsonl, "--limit", str(args.limit),
            "--sample", "--n-samples-per-item", str(args.k),
            "--temperature", str(args.temperature), "--top-p", str(args.top_p),
            "--experiment-seed", str(args.experiment_seed),
            "--dump-topk", "10", "--tag", args.tag,
        ]
        subprocess.run(cmd, check=True)

        if not args.skip_model_fit:
            model_short = model.split("/")[-1]
            run_dir = latest_run_dir(model_short, args.tag)
            subprocess.run(
                ["uv", "run", "python", "fit_confidence_model.py", "--run-dir", str(run_dir)],
                check=True)


if __name__ == "__main__":
    main()
