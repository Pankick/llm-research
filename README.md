# LLM Research

Output-stability and one-pass confidence-vs-correctness experiments on Qwen2.5,
run locally on Apple Silicon (M4 / MPS, bf16).

## Environment (uv)

Versions are pinned in `uv.lock` for reproducibility. To recreate the exact
environment on any machine:

```bash
# one-time: install uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# create .venv and install the locked versions
uv sync                      # core deps
uv sync --group notebook     # + JupyterLab / ipykernel
```

Run scripts inside the environment without activating it:

```bash
uv run python recursive_distribution_probe.py
uv run python one_pass_confidence.py
uv run python one_pass_confidence.py --model Qwen/Qwen2.5-1.5B-Instruct --jsonl gsm_symbolic.jsonl
```

(Or activate the usual way: `source .venv/bin/activate`.)

### Sampled / matrix-native confidence experiment (v3)

`one_pass_confidence.py` also supports reproducible stochastic sampling
(`--sample`), and the top-k probability matrix it can dump (`--dump-topk`) now
feeds a trained correctness model. See
`Experiment_Plan_v3_Sampled_Matrix_Confidence.md` for the full design.

```bash
# one model, one sanity check first: does sampling actually reproduce with a
# fixed seed on this machine?
uv run python verify_reproducibility.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --jsonl gsm_symbolic_main.jsonl --limit 2 --n-samples-per-item 5

# one model, sampled panel + the matrix-native correctness model
uv run python one_pass_confidence.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --jsonl gsm_symbolic_main.jsonl --limit 100 \
    --sample --n-samples-per-item 5 --temperature 0.8 --top-p 0.95 \
    --dump-topk 10 --tag sampled_v3
uv run python fit_confidence_model.py --run-dir results/one_pass/<the run above>

# all three sizes, end to end (generation + model fit per size)
uv run python run_sampled_panel.py
```

## Managing versions

- **Add a dependency:** `uv add <pkg>` — updates `pyproject.toml` and `uv.lock`.
- **Remove:** `uv remove <pkg>`.
- **Upgrade everything within the pins:** `uv lock --upgrade && uv sync`.
- **Reproduce elsewhere:** commit `pyproject.toml` + `uv.lock`; run `uv sync`.

The committed `uv.lock` is the source of truth for exact versions; `.venv/` is
disposable and git-ignored.

## Contents

| File | Purpose |
|------|---------|
| `recursive_distribution_probe.py` | Minimal probe: full next-token distribution captured recursively; confirms the 12 × ~152K shape. |
| `one_pass_confidence.py` | Core study: per-step softmax distributions during generation → confidence metrics vs answer correctness (AUROC / ECE). Greedy by default; `--sample` for reproducible stochastic generation; `--dump-topk K` to also save the per-step top-K probability matrix. |
| `matrix_features.py` | Turns a `topk_matrix.npz` top-k probability trajectory into per-run time-series features (trend, autocorrelation, rolling variance, ADF stat; full/num/ans-localized). Pure numpy/statsmodels/pandas, no torch. |
| `fit_confidence_model.py` | Fits a statsmodels Logit correctness model on `matrix_features.py` output, grouped-CV by problem. Reports alongside the existing scalar-metric AUROC table. |
| `sequence_model.py` | Placeholder for a raw-matrix sequence model (1D-CNN/LSTM) — stretch goal, not yet implemented; see the module docstring for why. |
| `verify_reproducibility.py` | Reruns a small `--sample` subset twice with identical seeds and diffs the output — the actual check that reproducibility survives sampling. |
| `run_sampled_panel.py` | Driver: runs the sampled experiment (generation + model fit) across some or all of the Qwen2.5 sizes with one consistent config. |
| `Experiment_Plan_v2_TokenRole_Confidence.md` | Active plan: token-role-localized single-pass confidence (calc/answer/trace), with real n=200 preliminary results. |
| `Experiment_Plan_v3_Sampled_Matrix_Confidence.md` | Extends v2: reproducible sampling + a trained model on the raw top-k probability matrix. |
| `Experiment_Design_HighDim_Stability.md` | Separate design doc for tracking the full output distribution as a distribution-valued time series *across sessions* (different axis from v2/v3's within-generation focus). |

Outputs are written to `results/` (git-ignored).

## Notes

- Apple Silicon: `device="mps"`, `dtype=torch.bfloat16` (float16 → NaNs on MPS).
- First run downloads model weights (~1 GB for Qwen2.5-0.5B) to the HF cache.
