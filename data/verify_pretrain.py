"""Phase 1 checks: run after prepare_pretrain.py.

Usage (from the project root):
    python data/verify_pretrain.py [--out tokenized] [--tokenizer tokenizer/tokenizer.json]

Checks
  1. tokenizer: vocab size, special-token IDs 0..5
  2. round-trip: decode(encode(doc)) == doc for 500 docs per source
  3. shards: uint16, every id < vocab, token totals match meta.json, no chat tokens in pretraining data
  4. mix: actual share of each source across the train shards
  5. spot-check: 20 random decoded windows written to logs/phase1_samples.txt for reading
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from data.common import EOT, SOURCES, SPECIAL_TOKENS  # noqa: E402

failures = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tokenized")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--samples", default="logs/phase1_samples.txt")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    meta = json.load(open(os.path.join(args.out, "meta.json")))
    vocab = tok.get_vocab_size()

    print("1. tokenizer")
    check(vocab == meta["vocab_size"] == 8192, f"vocab size {vocab}")
    check(all(tok.token_to_id(s) == i for i, s in enumerate(SPECIAL_TOKENS)), "special tokens have IDs 0..5")

    print("2. round-trip")
    for name in meta["encode"]:
        docs = list(itertools.islice(SOURCES[name](), 500))
        bad = sum(tok.decode(tok.encode(d).ids) != d for d in docs)
        check(bad == 0, f"{name}: {len(docs) - bad}/{len(docs)} docs decode back exactly")

    print("3. shards")
    total_train = 0
    chat_ids = [tok.token_to_id(s) for s in SPECIAL_TOKENS if s != EOT]
    for kind in ("val_shards", "train_shards"):
        for info in meta[kind]:
            a = np.load(os.path.join(args.out, info["file"]), mmap_mode="r")
            ok = a.dtype == np.uint16 and len(a) == info["tokens"] and int(a.max()) < vocab
            no_chat = not np.isin(a, chat_ids).any()
            check(ok and no_chat, f"{info['file']}: {len(a) / 1e6:.1f}M tokens, max id {int(a.max())}, "
                                  f"{int((a == 0).sum()):,} documents, chat tokens absent={no_chat}")
            if kind == "train_shards":
                total_train += len(a)
    planned = sum(p["tokens_total"] for p in meta["mix_plan"].values())
    check(total_train == planned, f"train tokens {total_train / 1e6:,.1f}M == planned {planned / 1e6:,.1f}M")

    print("4. mix")
    by_source = {}
    for info in meta["train_shards"]:
        for s, c in info["by_source"].items():
            by_source[s] = by_source.get(s, 0) + c
    for s, c in by_source.items():
        enc = meta["encode"][s]
        print(f"        {s:12s} {c / 1e6:8.1f}M tokens  {c / total_train:5.1%}   "
              f"{enc['chars_per_token']} chars/token   {enc['duplicates']:,} duplicates removed")
    shares = [{s: c / i["tokens"] for s, c in i["by_source"].items()} for i in meta["train_shards"][:-1]]
    if shares:  # every full shard should have roughly the global mix (proves interleaving)
        spread = max(max(sh[s] for sh in shares) - min(sh[s] for sh in shares) for s in by_source)
        check(spread < 0.02, f"each shard has the same mix (max spread {spread:.2%})")

    print("5. spot-check")
    rng = np.random.default_rng(0)
    os.makedirs(os.path.dirname(args.samples), exist_ok=True)
    with open(args.samples, "w", encoding="utf-8") as f:
        for i in range(20):
            info = meta["train_shards"][rng.integers(len(meta["train_shards"]))]
            a = np.load(os.path.join(args.out, info["file"]), mmap_mode="r")
            start = int(rng.integers(len(a) - 200))
            text = tok.decode(a[start:start + 200].tolist(), skip_special_tokens=False)
            f.write(f"===== sample {i + 1} ({info['file']} @ {start:,}) =====\n{text}\n\n")
    print(f"        wrote {args.samples}")

    print()
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
