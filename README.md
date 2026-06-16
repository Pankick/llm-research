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
| `one_pass_confidence.py` | One-pass study: per-step softmax distributions during a single greedy generation → confidence metrics vs answer correctness (AUROC / ECE). |
| `Experiment_Design_HighDim_Stability.md` | Design doc for tracking the full output distribution as a distribution-valued time series. |

Outputs are written to `results/` (git-ignored).

## Notes

- Apple Silicon: `device="mps"`, `dtype=torch.bfloat16` (float16 → NaNs on MPS).
- First run downloads model weights (~1 GB for Qwen2.5-0.5B) to the HF cache.
