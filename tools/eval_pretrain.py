"""Full evaluation of a pretrained (or fine-tuned) model: validation loss per source and the complete
BLiMP grammar test (67 tests x 1,000 pairs), with a per-field and per-test breakdown.

Usage (from the project root):
    python tools/eval_pretrain.py runs/medium/final.pt
    python tools/eval_pretrain.py runs/smoke/final.pt --device cpu --blimp-per-test 5 --val-batches 2   # quick test

Writes <run folder>/eval_<weights name>.json and prints a summary.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ModelConfig  # noqa: E402
from evaluation import load_blimp, sentence_logprobs, val_loss  # noqa: E402
from model import GPT  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-batches", type=int, default=100, help="per validation set (100 x 16 x 512 = 0.8M tokens)")
    ap.add_argument("--blimp-per-test", type=int, default=None, help="default: all 1,000 pairs of every test")
    args = ap.parse_args()

    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ck["config"])).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    meta = json.load(open(os.path.join("tokenized", "meta.json")))
    tokenizer = Tokenizer.from_file(meta["tokenizer"])
    t0 = time.time()

    results = {"weights": args.weights, "step": ck.get("step"), "val": {}}
    sets = {"all": "pretrain_val_000000.npy", **{s: f"val_{s}.npy" for s in meta["encode"]}}
    with torch.no_grad():
        for name, fname in sets.items():
            toks = np.load(os.path.join("tokenized", fname), mmap_mode="r")
            results["val"][name] = val_loss(model, toks, args.batch, args.val_batches, args.device)
            print(f"val loss {name:12s} {results['val'][name]:.4f}  (perplexity {np.exp(results['val'][name]):.2f})")

        pairs = load_blimp(per_test=args.blimp_per_test)
        good = sentence_logprobs(model, tokenizer, [p["good"] for p in pairs], args.device)
        bad = sentence_logprobs(model, tokenizer, [p["bad"] for p in pairs], args.device)
    per_field, per_test = defaultdict(list), defaultdict(list)
    for p, g, b in zip(pairs, good, bad):
        per_field[p["field"]].append(g > b)
        per_test[p["uid"]].append(g > b)
    acc = float(np.mean([g > b for g, b in zip(good, bad)]))
    results["blimp"] = {"accuracy": acc, "pairs": len(pairs),
                        "per_field": {f: float(np.mean(v)) for f, v in sorted(per_field.items())},
                        "per_test": {t: float(np.mean(v)) for t, v in sorted(per_test.items())}}
    print(f"\nBLiMP {acc:.1%} on {len(pairs):,} pairs (chance 50%)")
    for f, v in results["blimp"]["per_field"].items():
        print(f"  {f:22s} {v:.1%}")
    ranked = sorted(results["blimp"]["per_test"].items(), key=lambda kv: kv[1])
    print("  weakest tests:   " + ", ".join(f"{t} {v:.0%}" for t, v in ranked[:5]))
    print("  strongest tests: " + ", ".join(f"{t} {v:.0%}" for t, v in ranked[-5:]))

    out = os.path.join(os.path.dirname(args.weights),
                       f"eval_{os.path.splitext(os.path.basename(args.weights))[0]}.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nsaved {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
