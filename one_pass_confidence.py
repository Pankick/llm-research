#!/usr/bin/env python3
"""
One-pass confidence study
==========================
Research question: does the softmax distribution a model produces WHILE
generating an answer predict whether that answer is correct?

Design (single pass, no resampling):
  * one greedy generate() per problem, with output_logits=True, so the full
    per-step next-token distribution is captured in the SAME call.
  * the model finishes naturally (stops at EOS); a generous backstop
    (MAX_NEW_TOKENS) only guards against non-termination. Generations that hit
    the backstop are flagged `incomplete` and excluded from the correctness
    analysis (so we never score "we cut it off" as "model was wrong").
  * from the distributions we compute a basket of confidence/uncertainty
    metrics, both aggregated over the whole trace AND localized to the answer
    token(s) after '####'.
  * we extract the answer, label it correct / wrong / incomplete, and at the
    end evaluate how well each metric separates correct from wrong
    (selective-prediction AUROC) plus a simple calibration (ECE) for the
    probability-like metrics.

Heavy imports (torch, transformers) live inside functions so the pure helpers
(parsing, localization, AUROC, ECE) can be unit-tested without a GPU.

Run on the M4:
    python3 one_pass_confidence.py                 # builtin panel, 0.5B
    python3 one_pass_confidence.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

import os, re, json, math, argparse, statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

# ----------------------------- defaults ------------------------------------
DEFAULT_MODEL  = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 1024          # backstop only; the model should stop at EOS first
TOPK_MASS_K    = 10
RESULTS_ROOT   = Path("results/one_pass")

SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, then give the "
    "final numeric answer on its own last line in the exact format: #### <number>"
)

# Builtin GSM8K-style panel (integer gold). NOTE: the originals are likely
# memorized -> stability/confidence are inflated. For the real run, swap to
# perturbed items (apple/GSM-Symbolic or GSM-Plus) via --jsonl. This panel is
# for getting the pipeline working end-to-end.
BUILTIN_PANEL = [
    ("Natalia sold clips to 48 friends in April, then sold half as many in May. "
     "How many clips did she sell altogether?", 72),
    ("Weng earns $12 an hour for babysitting. Yesterday she babysat for 50 minutes. "
     "How much did she earn?", 10),
    ("Betty wants a $100 wallet. She has half the money. Her parents give her $15, and "
     "her grandparents give twice as much as her parents. How much more does she need?", 5),
    ("James writes a 3-page letter to 2 different friends twice a week. "
     "How many pages does he write in a year?", 624),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. "
     "How many bolts in total does it take?", 3),
    ("Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many "
     "sheep as Seattle. Seattle has 20 sheep. How many sheep do they have altogether?", 260),
    ("A store had 120 apples. It sold one third in the morning and one quarter of the "
     "remaining apples in the afternoon. How many apples are left?", 60),
    ("Tom has 3 red marbles and 4 times as many blue marbles. He gives away half of his "
     "blue marbles. How many blue marbles does he have left?", 6),
    ("A bus has 50 seats. Two fifths are occupied when it leaves. At the next stop 10 more "
     "people board and sit down. How many seats are now empty?", 20),
    ("Sarah buys 5 notebooks at $3 each and 2 pens at $2 each. She pays with a $20 bill. "
     "How much change does she get?", 1),
]

# =====================================================================
#  Pure helpers  (no torch -> unit-testable)
# =====================================================================
def normalize_num(s):
    s = s.replace(",", "").strip()
    try:
        f = float(s)
        return int(f) if f.is_integer() else round(f, 4)
    except ValueError:
        return None

NUM_RE = re.compile(r"[-+]?[\d,]*\.?\d+")

def extract_answer(text):
    r"""Answer precedence: '#### <num>'  ->  LaTeX \boxed{...}  ->  last number.
    The instruct models frequently ignore the '####' format and answer in
    \boxed{}, so we read that explicitly instead of falling through to the
    last-number heuristic (which mislabels e.g. '\boxed{156} ... 6 kilometers')."""
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]*\.?\d+)", text)
    if m:
        return normalize_num(m[-1])
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if b:
        inner = re.sub(r"\\text\{[^}]*\}|\$|\\,|\s", "", b[-1])
        n = NUM_RE.findall(inner)
        if n:
            return normalize_num(n[-1])
    nums = NUM_RE.findall(text)
    return normalize_num(nums[-1]) if nums else None

def is_compute_tok(s):
    """A generated token that carries computation: contains a digit or is an
    arithmetic operator. Used to localize metrics to where the model is actually
    producing numbers, away from near-deterministic LaTeX/formatting tokens."""
    s = s.strip()
    if not s:
        return False
    return bool(re.search(r"\d", s)) or s in {"+", "-", "*", "/", "=", "×", "÷", "−"}

def topk_entropies(sorted_probs):
    """Two top-k entropy variants (bits) from a DESCENDING list of head probs.
    - trunc_entropy_k: the head's own contribution to the full Shannon entropy,
      with the ~151K-token tail dropped (kills tail float-jitter; <= full entropy).
    - head_entropy_k: entropy of the top-k AFTER renormalizing them to sum to 1
      (how evenly mass is split among the top candidates; range [0, log2 k])."""
    def trunc(k):
        return -sum(p * math.log2(p + 1e-12) for p in sorted_probs[:k])
    def head(k):
        q = sorted_probs[:k]; s = sum(q) + 1e-12
        return -sum((p / s) * math.log2(p / s + 1e-12) for p in q)
    return {
        "trunc_entropy_10": trunc(10), "trunc_entropy_20": trunc(20),
        "head_entropy_10":  head(10),  "head_entropy_20":  head(20),
    }

def locate_answer_steps(token_strings):
    """Given the per-step decoded token strings of the generation (token_strings[i]
    is the text of generated token i), return the step indices that make up the
    final numeric answer.

    Strategy: find the last '####' marker in the concatenated text, then take the
    following contiguous run of tokens whose text contains number characters. If
    there is no marker, fall back to the LAST numeric run anywhere. Heuristic, but
    it only needs to land on the answer digits, and it is verified on synthetic
    cases in the unit tests.
    """
    full = "".join(token_strings)
    marker_pos = full.rfind("####")
    # character index -> step index map
    starts, c = [], 0
    for s in token_strings:
        starts.append(c)
        c += len(s)

    def is_num_tok(s):
        return bool(s.strip()) and bool(re.search(r"\d", s)) and \
               all(ch.isdigit() or ch in " $.,+-\n" for ch in s)

    if marker_pos != -1:
        first_step = next((i for i, st in enumerate(starts) if st >= marker_pos), None)
        if first_step is None:
            return []
        steps, seen = [], False
        for i in range(first_step, len(token_strings)):
            if is_num_tok(token_strings[i]):
                steps.append(i); seen = True
            elif seen and token_strings[i].strip() not in ("", "$"):
                break
        return steps
    # fallback: last contiguous numeric run
    runs, cur = [], []
    for i, s in enumerate(token_strings):
        if is_num_tok(s):
            cur.append(i)
        else:
            if cur:
                runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    return runs[-1] if runs else []

def auroc(scores, labels):
    """AUROC via the Mann-Whitney U statistic. labels: 1 = positive (correct).
    Returns None if only one class is present."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    # rank-based U
    paired = sorted(zip(scores, labels), key=lambda t: t[0])
    ranks, i, n = [0.0] * len(paired), 0, len(paired)
    while i < n:                      # average ranks for ties
        j = i
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        r = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[k] = r
        i = j
    sum_pos = sum(r for r, (_, y) in zip(ranks, paired) if y == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)

def ece(confidences, labels, n_bins=10):
    """Expected Calibration Error for confidences in [0,1] interpreted as
    P(correct). labels: 1 = correct."""
    if not confidences:
        return None
    bins = [[] for _ in range(n_bins)]
    for c, y in zip(confidences, labels):
        b = min(int(c * n_bins), n_bins - 1)
        bins[b].append((c, y))
    total, err = len(confidences), 0.0
    for b in bins:
        if not b:
            continue
        conf = sum(c for c, _ in b) / len(b)
        acc = sum(y for _, y in b) / len(b)
        err += (len(b) / total) * abs(acc - conf)
    return err

# metric orientation: name -> +1 if higher means MORE confident, else -1
METRIC_ORIENT = {
    "mean_entropy": -1, "max_entropy": -1, "mean_top1": +1, "min_top1": +1,
    "mean_margin": +1, "mean_topk_mass": +1, "seq_loglik_norm": +1,
    "ans_entropy": -1, "ans_top1": +1, "ans_margin": +1,
    # anti-dilution: localized to numeric tokens + hesitation rate
    "num_entropy": -1, "num_min_top1": +1, "low_conf_frac": -1,
    # top-k head entropy: tail-stripped (trunc) vs renormalized (head)
    "trunc_entropy_10": -1, "trunc_entropy_20": -1,
    "head_entropy_10": -1, "head_entropy_20": -1,
}

# =====================================================================
#  Model-dependent code  (torch / transformers imported lazily)
# =====================================================================
def get_device(torch):
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("MPS unavailable -> CPU (slow).")
    return torch.device("cpu")

def dist_functionals(probs, torch):
    """Scalar functionals of one full next-token distribution (probs: (V,))."""
    p = probs
    H = -(p * torch.log2(p + 1e-12)).sum().item()
    vals = torch.topk(p, max(TOPK_MASS_K, 20)).values   # top-20 probs, descending
    out = {
        "entropy": H,
        "top1": vals[0].item(),
        "margin": (vals[0] - vals[1]).item(),
        "topk_mass": vals[:TOPK_MASS_K].sum().item(),
    }
    out.update(topk_entropies(vals.tolist()))
    return out

def run_one_problem(model, tok, torch, question, gold):
    device = next(model.parameters()).device
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(device)
    prompt_len = enc.input_ids.shape[1]

    with torch.inference_mode():
        out = model.generate(
            **enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
            return_dict_in_generate=True, output_logits=True,
            pad_token_id=tok.eos_token_id)

    gen_ids = out.sequences[0, prompt_len:].tolist()
    step_logits = out.logits                      # tuple len = #generated tokens
    eos = tok.eos_token_id
    # strip a trailing EOS for analysis, remember finish reason
    finished = len(gen_ids) > 0 and gen_ids[-1] == eos
    incomplete = (len(gen_ids) >= MAX_NEW_TOKENS) and not finished
    core = gen_ids[:-1] if finished else gen_ids   # tokens we actually score

    # per-step full-distribution functionals + chosen-token logprob
    per_step, chosen_lp, tok_strings = [], [], []
    for i, tid in enumerate(core):
        logits = step_logits[i][0].float()
        probs = torch.softmax(logits, dim=-1)
        per_step.append(dist_functionals(probs, torch))
        lp = torch.log_softmax(logits, dim=-1)[tid].item()
        chosen_lp.append(lp)
        tok_strings.append(tok.decode([tid]))

    text = tok.decode(core, skip_special_tokens=True)
    pred = extract_answer(text)
    correct = (pred is not None) and (pred == gold)

    def agg(key, fn):
        xs = [s[key] for s in per_step]
        return fn(xs) if xs else None

    metrics = {
        "mean_entropy":   agg("entropy", statistics.mean),
        "max_entropy":    agg("entropy", max),
        "mean_top1":      agg("top1", statistics.mean),
        "min_top1":       agg("top1", min),
        "mean_margin":    agg("margin", statistics.mean),
        "mean_topk_mass": agg("topk_mass", statistics.mean),
        "seq_loglik_norm": (statistics.mean(chosen_lp) if chosen_lp else None),
        "trunc_entropy_10": agg("trunc_entropy_10", statistics.mean),
        "trunc_entropy_20": agg("trunc_entropy_20", statistics.mean),
        "head_entropy_10":  agg("head_entropy_10", statistics.mean),
        "head_entropy_20":  agg("head_entropy_20", statistics.mean),
    }
    # answer-localized metrics
    ans_steps = locate_answer_steps(tok_strings)
    if ans_steps:
        metrics["ans_entropy"] = statistics.mean(per_step[i]["entropy"] for i in ans_steps)
        metrics["ans_top1"]    = statistics.mean(per_step[i]["top1"] for i in ans_steps)
        metrics["ans_margin"]  = statistics.mean(per_step[i]["margin"] for i in ans_steps)
    else:
        metrics["ans_entropy"] = metrics["ans_top1"] = metrics["ans_margin"] = None

    # anti-dilution metrics: localize to numeric/operator tokens + hesitation rate
    num_idx = [i for i, s in enumerate(tok_strings) if is_compute_tok(s)]
    metrics["num_entropy"]  = (statistics.mean(per_step[i]["entropy"] for i in num_idx)
                               if num_idx else None)
    metrics["num_min_top1"] = (min(per_step[i]["top1"] for i in num_idx)
                               if num_idx else None)
    metrics["low_conf_frac"] = (sum(1 for s in per_step if s["top1"] < 0.5) / len(per_step)
                                if per_step else None)

    return {
        "gold": gold, "pred": pred, "correct": bool(correct),
        "incomplete": bool(incomplete), "finished_eos": bool(finished),
        "n_tokens": len(core), "answer_steps": len(ans_steps),
        "metrics": metrics, "text": text,
    }

def evaluate(rows):
    """AUROC (correct vs wrong, excluding incompletes) + ECE for prob-like metrics."""
    usable = [r for r in rows if not r["incomplete"] and r["pred"] is not None]
    labels = [1 if r["correct"] else 0 for r in usable]
    report = {"n_total": len(rows), "n_usable": len(usable),
              "n_correct": sum(labels), "n_incomplete": sum(r["incomplete"] for r in rows),
              "auroc": {}, "ece": {}, "mean_by_class": {}}
    for name, orient in METRIC_ORIENT.items():
        pairs = [(r["metrics"].get(name), y) for r, y in zip(usable, labels)
                 if r["metrics"].get(name) is not None]
        if len(pairs) < 4:
            continue
        scores = [orient * v for v, _ in pairs]   # orient so higher = more confident
        ys = [y for _, y in pairs]
        a = auroc(scores, ys)
        report["auroc"][name] = None if a is None else round(a, 4)
        cor = [v for (v, _), y in zip(pairs, ys) if y == 1]
        wro = [v for (v, _), y in zip(pairs, ys) if y == 0]
        report["mean_by_class"][name] = {
            "correct": round(statistics.mean(cor), 4) if cor else None,
            "wrong":   round(statistics.mean(wro), 4) if wro else None}
    for name in ("mean_top1", "ans_top1"):
        pairs = [(r["metrics"].get(name), y) for r, y in zip(usable, labels)
                 if r["metrics"].get(name) is not None]
        if len(pairs) >= 4:
            e = ece([v for v, _ in pairs], [y for _, y in pairs])
            report["ece"][name] = None if e is None else round(e, 4)
    return report

def load_panel(args):
    if args.jsonl:
        items = []
        for line in Path(args.jsonl).read_text().splitlines():
            line = line.strip()
            if line:
                d = json.loads(line)
                items.append((d["question"], normalize_num(str(d["answer"]))))
        return items[: args.limit] if args.limit else items
    panel = BUILTIN_PANEL
    return panel[: args.limit] if args.limit else panel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--jsonl", default=None,
                    help="JSONL with {'question','answer'} per line (e.g. GSM-Symbolic export)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None,
                    help="optional label appended to the run folder name")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device(torch)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(device).eval()
    print(f"Model: {args.model} | device: {device} | vocab: {model.config.vocab_size}")

    panel = load_panel(args)
    rows = []
    for i, (q, gold) in enumerate(panel):
        r = run_one_problem(model, tok, torch, q, gold)
        rows.append(r)
        flag = "INCOMPLETE" if r["incomplete"] else ("OK " if r["correct"] else "wrong")
        m = r["metrics"]
        print(f"[{i+1}/{len(panel)}] {flag} pred={r['pred']} gold={gold} "
              f"| n_tok={r['n_tokens']} ans_steps={r['answer_steps']} "
              f"| meanH={m['mean_entropy']:.2f} ans_top1="
              f"{(m['ans_top1'] if m['ans_top1'] is not None else float('nan')):.3f}")

    report = evaluate(rows)

    # --- unique, self-describing run folder so no run is ever overwritten ---
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_short = args.model.split("/")[-1]
    panel_name = Path(args.jsonl).stem if args.jsonl else "builtin"
    parts = [ts, model_short, panel_name, f"n{len(panel)}"]
    if args.tag:
        parts.append(re.sub(r"[^A-Za-z0-9_-]+", "-", args.tag))
    run_id = "_".join(parts)
    run_dir = RESULTS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    acc = (report["n_correct"] / report["n_usable"]) if report["n_usable"] else None
    meta = {
        "run_id": run_id, "timestamp": ts, "model": args.model,
        "panel": panel_name, "jsonl": args.jsonl, "limit": args.limit,
        "tag": args.tag, "max_new_tokens": MAX_NEW_TOKENS,
        "n_total": report["n_total"], "n_usable": report["n_usable"],
        "n_correct": report["n_correct"], "n_incomplete": report["n_incomplete"],
        "accuracy": round(acc, 4) if acc is not None else None,
        "auroc": report["auroc"], "ece": report["ece"],
    }
    (run_dir / "per_item.json").write_text(json.dumps(rows, indent=2))
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    # append a one-line summary to a cross-run index for easy comparison
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    with (RESULTS_ROOT / "runs_index.jsonl").open("a") as fh:
        fh.write(json.dumps(meta) + "\n")

    print("\n==== one-pass confidence vs correctness ====")
    print(f"usable={report['n_usable']}  correct={report['n_correct']}  "
          f"incomplete={report['n_incomplete']}  acc={meta['accuracy']}")
    print(f"{'metric':<16}{'AUROC':>8}   mean(correct / wrong)")
    for name in METRIC_ORIENT:
        if name in report["auroc"]:
            mb = report["mean_by_class"][name]
            print(f"{name:<16}{str(report['auroc'][name]):>8}   "
                  f"{mb['correct']} / {mb['wrong']}")
    if report["ece"]:
        print("ECE:", report["ece"])
    print(f"\nsaved -> {run_dir}/  (per_item.json, report.json, run_meta.json)")
    print(f"index  -> {RESULTS_ROOT}/runs_index.jsonl")

if __name__ == "__main__":
    main()
