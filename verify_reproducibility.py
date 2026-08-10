#!/usr/bin/env python3
"""
Reproducibility validation for --sample mode
=============================================
Runs a small subset of the panel TWICE with identical experiment_seed and
compares the generated token sequences. This is the "actually check, don't
just claim" step from Experiment_Plan_v3_Sampled_Matrix_Confidence.md §5.2 --
MPS sampling determinism is not guaranteed the way greedy decoding is
(Experiment_Design_HighDim_Stability.md §2 already flags MPS float jitter as a
noise floor for the deterministic teacher-forced probes; sampling adds a
second, sharper failure mode where a seed could fail to reproduce the actual
*chosen tokens*, not just distributional jitter). Run this once per
(model, environment) combination before trusting any downstream sampled
results from that combination.

Usage:
    uv run python verify_reproducibility.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --jsonl gsm_symbolic_main.jsonl --limit 2 --n-samples-per-item 5
"""

import argparse

from one_pass_confidence import (
    get_device, load_panel, run_one_problem, derive_seed,
    DEFAULT_MODEL, DEFAULT_TEMPERATURE, DEFAULT_TOP_P,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--jsonl", default=None,
                    help="JSONL with {'question','answer'} per line; omit for the builtin panel")
    ap.add_argument("--limit", type=int, default=2,
                    help="number of panel items to check (keep small -- this runs everything twice)")
    ap.add_argument("--n-samples-per-item", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    ap.add_argument("--experiment-seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device(torch)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device).eval()
    print(f"Model: {args.model} | device: {device}")

    panel = load_panel(args)

    def run_pass():
        seqs = []
        for i, (q, gold) in enumerate(panel):
            for s in range(args.n_samples_per_item):
                seed = derive_seed(args.experiment_seed, i, s)
                r = run_one_problem(model, tok, torch, q, gold, do_sample=True,
                                     temperature=args.temperature, top_p=args.top_p,
                                     seed=seed)
                seqs.append((i, s, seed, r["text"]))
        return seqs

    print(f"Pass 1/2 ({len(panel)} items x {args.n_samples_per_item} samples)...")
    pass1 = run_pass()
    print("Pass 2/2 (identical seeds)...")
    pass2 = run_pass()

    n_total = len(pass1)
    n_match = sum(1 for a, b in zip(pass1, pass2) if a[3] == b[3])

    print(f"\n==== reproducibility check: {n_match}/{n_total} identical ====")
    for (i, s, seed, t1), (_, _, _, t2) in zip(pass1, pass2):
        status = "OK    " if t1 == t2 else "DIFFER"
        print(f"[{status}] item={i} sample={s} seed={seed}")
        if t1 != t2:
            print(f"    pass1: {t1[:80]!r}")
            print(f"    pass2: {t2[:80]!r}")

    if n_match < n_total:
        print(f"\nWARNING: {n_total - n_match}/{n_total} runs were NOT reproducible on "
              f"{device}. Sampled results from this (model, device) combination should be "
              f"treated as non-reproducible until this is resolved or documented as a known "
              f"limitation in the writeup.")
    else:
        print(f"\nAll {n_total} runs reproduced exactly on {device}.")


if __name__ == "__main__":
    main()
