#!/usr/bin/env python3
"""
Export apple/GSM-Symbolic to a JSONL panel for one_pass_confidence.py.

GSM-Symbolic re-instantiates GSM8K templates with fresh numbers (and, for the
p1/p2 configs, extra clauses), so the items are not memorized -> the model
makes real mistakes, giving both correct AND wrong answers to study.

Output: one JSON object per line: {"question": <str>, "answer": <number>}

Usage (on the Mac, inside the env):
    uv run python export_gsm_symbolic.py                 # p1, 200 items
    uv run python export_gsm_symbolic.py --config main --n 250
    uv run python export_gsm_symbolic.py --config p1 --n 30 --out quick.jsonl

Then:
    uv run python one_pass_confidence.py --jsonl gsm_symbolic_p1.jsonl
"""
import argparse, json, re
from pathlib import Path

ANS_RE = re.compile(r"####\s*\$?\s*([-+]?[\d,]*\.?\d+)")
NUM_RE = re.compile(r"[-+]?[\d,]*\.?\d+")

def to_number(s):
    s = s.replace(",", "").strip()
    try:
        f = float(s)
        return int(f) if f.is_integer() else round(f, 4)
    except ValueError:
        return None

def gold_from_answer(ans):
    """GSM-Symbolic answers end in '#### <number>'; fall back to the last number."""
    ans = str(ans)
    m = ANS_RE.findall(ans)
    if m:
        return to_number(m[-1])
    nums = NUM_RE.findall(ans)
    return to_number(nums[-1]) if nums else None

def pick_columns(cols):
    # exact names first (GSM-Symbolic uses 'question' and 'answer'); avoid the
    # 'original_question' / 'original_answer' columns.
    qcol = "question" if "question" in cols else next(
        (c for c in cols if "question" in c.lower() and "original" not in c.lower()), None)
    acol = "answer" if "answer" in cols else next(
        (c for c in cols if "answer" in c.lower() and "original" not in c.lower()), None)
    return qcol, acol

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="p1", choices=["main", "p1", "p2"])
    ap.add_argument("--n", type=int, default=200, help="number of items to export")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"gsm_symbolic_{args.config}.jsonl"

    from datasets import load_dataset
    ds = load_dataset("apple/GSM-Symbolic", args.config, split="test")
    qcol, acol = pick_columns(ds.column_names)
    if qcol is None or acol is None:
        raise SystemExit(f"Could not find question/answer columns in {ds.column_names}")

    ds = ds.shuffle(seed=args.seed)
    rows, skipped = [], 0
    for r in ds:
        g = gold_from_answer(r[acol])
        if g is None:
            skipped += 1
            continue
        rows.append({"question": str(r[qcol]).strip(), "answer": g})
        if len(rows) >= args.n:
            break

    Path(out).write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    print(f"wrote {len(rows)} items -> {out}  (config={args.config}, "
          f"cols={qcol!r}/{acol!r}, skipped={skipped})")

if __name__ == "__main__":
    main()
