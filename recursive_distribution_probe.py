#!/usr/bin/env python3
"""
Minimal probe — does Qwen2.5 forecast a next-token probability distribution
recursively (autoregressively), and what is the dimensionality?

At each step we:
  1. run one forward pass,
  2. take the logits at the LAST position  -> a vector of size = vocab_size,
  3. softmax it -> a probability distribution over ALL possible next tokens,
  4. pick one token (greedy or sampled),
  5. append it and feed the whole thing back in  <- this is the recursion.

After N steps we stack the N distributions into an (N x vocab) array to show,
concretely, that a 12-token continuation is a 12 x ~152K object.

Run on the M4:
    python3 recursive_distribution_probe.py
First run downloads the model (~1 GB for 0.5B).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------- knobs ---------------------------------------
MODEL       = "Qwen/Qwen2.5-0.5B-Instruct"  # smallest/fastest; swap to "...-1.5B-Instruct"
N_STEPS     = 12                            # tokens to generate = distributions to collect
GREEDY      = True                          # True = deterministic argmax; False = sample
TEMPERATURE = 0.7                           # only used when GREEDY = False
PROMPT      = "Q: What is 17 + 26? Show your steps.\nA:"

# --------------------------------------------------------------------------
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("MPS unavailable -> falling back to CPU (slow).")
    return torch.device("cpu")

def main():
    dev = get_device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16).to(dev).eval()

    V = model.config.vocab_size
    print(f"Model: {MODEL}  |  device: {dev}")
    print(f"Dimension of ONE token's output distribution = vocab_size = {V}\n")

    text = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(dev)

    dists = []
    with torch.inference_mode():
        for step in range(N_STEPS):
            logits = model(ids).logits[0, -1].float()      # (V,)  logits for the next token
            probs  = torch.softmax(logits, dim=-1)         # (V,)  distribution over next token
            dists.append(probs.cpu())

            # diagnostics for this step
            H = -(probs * torch.log2(probs + 1e-12)).sum().item()   # entropy, bits
            top_p, top_i = probs.topk(5)
            top_str = ", ".join(f"{tok.decode([int(i)])!r}:{p:.3f}"
                                for p, i in zip(top_p.tolist(), top_i.tolist()))

            # pick the next token
            if GREEDY:
                nxt = top_i[0]
            else:
                nxt = torch.multinomial(torch.softmax(logits / TEMPERATURE, -1), 1)[0]

            print(f"step {step:2d} | dist dim = {probs.shape[0]} | H = {H:5.2f} bits "
                  f"| next = {tok.decode([int(nxt)])!r}")
            print(f"          top-5: {top_str}")

            ids = torch.cat([ids, nxt.view(1, 1)], dim=1)  # <-- recursion: feed token back

    series = torch.stack(dists)                            # (N_STEPS, V)
    print("\n" + "=" * 60)
    print(f"Stacked distribution series shape: {tuple(series.shape)}")
    print(f"  = {series.shape[0]} generated tokens  x  {series.shape[1]} vocab dimensions")
    row_sums_ok = torch.allclose(series.sum(1), torch.ones(series.shape[0]), atol=1e-3)
    print(f"Each step's distribution sums to 1: {row_sums_ok}")
    print(f"Dense float32 footprint: {series.numel() * 4 / 1e6:.1f} MB "
          f"(why we store top-k, not dense, at scale)")
    print(f"Generated continuation: {tok.decode(ids[0, -N_STEPS:])!r}")

if __name__ == "__main__":
    main()
