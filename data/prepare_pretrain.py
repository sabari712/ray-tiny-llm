"""Phase 1c: encode the cleaned sources and write interleaved uint16 token shards.

Every document is prefixed with <|endoftext|>, tokens go into fixed-size uint16 shards, and
documents may span shard boundaries. Several sources are interleaved at the document level, each
source gets its own validation split, and worker pools sit behind a __main__ guard (needed on Windows).

Usage (from the project root):
    python data/prepare_pretrain.py                       # encode + mix
    python data/prepare_pretrain.py --stage mix --repeat simplewiki=2 --cap cosmopedia=400000000

Stage "encode": tokenized/tmp/<source>.bin (+ offsets) and tokenized/val_<source>.npy
Stage "mix":    tokenized/pretrain_val_000000.npy, tokenized/pretrain_train_0000NN.npy, meta.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from data.common import EOT, SOURCES  # noqa: E402

OUT = "tokenized"
TMP = os.path.join(OUT, "tmp")
SHARD_TOKENS = 100_000_000
VAL_EVERY = 200          # 1 in 200 documents (0.5%) goes to validation
BATCH_CHARS = 8_000_000  # encode in batches of about this many characters
SEED = 1337


def doc_hash(doc: str) -> int:
    return int.from_bytes(hashlib.blake2b(doc.encode("utf-8"), digest_size=8).digest(), "little")


# --------------------------------------------------------------------------- stage 1: encode

def encode_source(name, tok, seen):
    eot_id = tok.token_to_id(EOT)
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
    stats = dict(docs_read=0, duplicates=0, train_docs=0, val_docs=0, chars=0, train_tokens=0, val_tokens=0)
    lengths, val_parts = [], []
    t0 = time.time()

    with open(os.path.join(TMP, f"{name}.bin"), "wb") as fout:
        batch, batch_val, batch_chars = [], [], 0

        def flush():
            for doc_is_val, enc in zip(batch_val, encode(batch)):
                ids = np.empty(len(enc.ids) + 1, dtype=np.uint16)
                ids[0] = eot_id
                ids[1:] = enc.ids
                if doc_is_val:
                    val_parts.append(ids)
                    stats["val_tokens"] += len(ids)
                else:
                    ids.tofile(fout)
                    lengths.append(len(ids))
                    stats["train_tokens"] += len(ids)

        for doc in SOURCES[name]():
            stats["docs_read"] += 1
            h = doc_hash(doc)
            if h in seen:
                stats["duplicates"] += 1
                continue
            seen.add(h)
            is_val = h % VAL_EVERY == 0
            stats["val_docs" if is_val else "train_docs"] += 1
            stats["chars"] += len(doc)
            batch.append(doc)
            batch_val.append(is_val)
            batch_chars += len(doc)
            if batch_chars >= BATCH_CHARS:
                flush()
                batch, batch_val, batch_chars = [], [], 0
                print(f"\r  [{name}] {stats['docs_read']:,} docs, "
                      f"{(stats['train_tokens'] + stats['val_tokens']) / 1e6:,.0f}M tokens, "
                      f"{time.time() - t0:.0f}s", end="", flush=True)
        if batch:
            flush()

    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.asarray(lengths, dtype=np.int64), out=offsets[1:])
    np.save(os.path.join(TMP, f"{name}_offsets.npy"), offsets)
    np.save(os.path.join(OUT, f"val_{name}.npy"), np.concatenate(val_parts) if val_parts else np.zeros(0, np.uint16))
    # also keep val documents separately so the mixed val shard can be shuffled by document
    np.save(os.path.join(TMP, f"{name}_val_lengths.npy"), np.asarray([len(p) for p in val_parts], dtype=np.int64))

    total_tokens = stats["train_tokens"] + stats["val_tokens"]
    stats["chars_per_token"] = round(stats["chars"] / max(1, total_tokens), 3)
    stats["seconds"] = round(time.time() - t0)
    print(f"\r  [{name}] done: {stats['train_docs']:,} train docs, {stats['train_tokens'] / 1e6:,.1f}M train tokens, "
          f"{stats['val_tokens'] / 1e6:.2f}M val tokens, {stats['duplicates']:,} duplicates removed, "
          f"{stats['chars_per_token']} chars/token, {stats['seconds']}s")
    # written last: its presence marks this source as fully encoded (lets an interrupted run resume)
    json.dump(stats, open(os.path.join(TMP, f"{name}_stats.json"), "w"), indent=2)
    return stats


# --------------------------------------------------------------------------- stage 2: mix

def write_shards(prefix, start_index, pieces, rng_order, source_names):
    """pieces(i) -> (source_idx, uint16 array). Writes SHARD_TOKENS-sized .npy shards in the given order."""
    buf = np.empty(SHARD_TOKENS, dtype=np.uint16)
    fill, shard, written = 0, start_index, []
    per_source = np.zeros(len(source_names), dtype=np.int64)

    def save(n):
        path = os.path.join(OUT, f"{prefix}_{shard:06d}.npy")
        np.save(path, buf[:n])
        written.append({"file": os.path.basename(path), "tokens": int(n),
                        "by_source": {s: int(c) for s, c in zip(source_names, per_source)}})
        per_source[:] = 0
        print(f"  wrote {path} ({n / 1e6:.1f}M tokens)", flush=True)

    for i in rng_order:
        src, toks = pieces(i)
        pos = 0
        while pos < len(toks):
            take = min(len(toks) - pos, SHARD_TOKENS - fill)
            buf[fill:fill + take] = toks[pos:pos + take]
            per_source[src] += take
            fill += take
            pos += take
            if fill == SHARD_TOKENS:
                save(fill)
                shard += 1
                fill = 0
    if fill:
        save(fill)
    return written


def mix(names, repeat, cap):
    rng = np.random.default_rng(SEED)
    mms, offs = [], []
    for name in names:
        mms.append(np.memmap(os.path.join(TMP, f"{name}.bin"), dtype=np.uint16, mode="r"))
        offs.append(np.load(os.path.join(TMP, f"{name}_offsets.npy")))

    # ---- train: list every (source, doc) entry, apply caps and repeats, shuffle globally
    src_ids, doc_ids, plan = [], [], {}
    for s, name in enumerate(names):
        n_docs = len(offs[s]) - 1
        order = np.arange(n_docs)
        if name in cap:  # keep a random subset of documents up to the token cap
            order = rng.permutation(n_docs)
            lens = np.diff(offs[s])[order]
            order = np.sort(order[: int(np.searchsorted(np.cumsum(lens), cap[name])) + 1])
        reps = repeat.get(name, 1)
        tokens_once = int(np.diff(offs[s])[order].sum())
        plan[name] = {"docs": int(len(order)), "tokens_once": tokens_once, "repeat": reps,
                      "tokens_total": tokens_once * reps}
        for _ in range(reps):
            src_ids.append(np.full(len(order), s, dtype=np.int8))
            doc_ids.append(order.astype(np.int64))
    src_ids, doc_ids = np.concatenate(src_ids), np.concatenate(doc_ids)
    perm = rng.permutation(len(src_ids))
    total = sum(p["tokens_total"] for p in plan.values())
    for name, p in plan.items():
        p["share"] = round(p["tokens_total"] / total, 3)
        print(f"  plan {name:12s} {p['docs']:>9,} docs x{p['repeat']}  {p['tokens_total'] / 1e6:8.1f}M tokens  ({p['share']:.0%})")
    print(f"  total train tokens: {total / 1e6:,.1f}M")

    def train_piece(i):
        s, d = src_ids[i], doc_ids[i]
        return s, mms[s][offs[s][d]:offs[s][d + 1]]

    # ---- val: mixed, shuffled by document (shard 0), per-source files already written
    val_docs = []
    for s, name in enumerate(names):
        toks = np.load(os.path.join(OUT, f"val_{name}.npy"))
        lens = np.load(os.path.join(TMP, f"{name}_val_lengths.npy"))
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        val_docs += [(s, toks[a:a + n]) for a, n in zip(starts, lens)]
    val_order = rng.permutation(len(val_docs))

    print("writing validation shard ...")
    val_info = write_shards("pretrain_val", 0, lambda i: val_docs[i], val_order, names)
    print("writing train shards ...")
    train_info = write_shards("pretrain_train", 1, train_piece, perm, names)
    return plan, val_info, train_info


# --------------------------------------------------------------------------- main

def parse_kv(items, cast):
    out = {}
    for item in items or []:
        k, v = item.split("=")
        out[k] = cast(v)
    return out


def main():
    global OUT, TMP
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["encode", "mix", "all"], default="all")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--repeat", nargs="*", default=["simplewiki=2"], help="SOURCE=N epochs of that source")
    ap.add_argument("--cap", nargs="*", default=[], help="SOURCE=MAX_TOKENS before repeats")
    ap.add_argument("--out", default=OUT, help="output folder (use another one for test runs)")
    ap.add_argument("--force", action="store_true", help="re-encode sources that are already done")
    args = ap.parse_args()

    OUT, TMP = args.out, os.path.join(args.out, "tmp")
    os.makedirs(TMP, exist_ok=True)
    meta_path = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    if args.stage in ("encode", "all"):
        tok = Tokenizer.from_file(args.tokenizer)
        seen = set()  # exact-duplicate filter; sources skipped below don't contribute hashes
        meta["encode"] = meta.get("encode", {})
        meta["tokenizer"] = args.tokenizer
        meta["vocab_size"] = tok.get_vocab_size()
        for name in args.sources:
            stats_path = os.path.join(TMP, f"{name}_stats.json")
            if os.path.exists(stats_path) and not args.force:
                meta["encode"][name] = json.load(open(stats_path))
                print(f"skipping {name}: already encoded ({meta['encode'][name]['train_tokens'] / 1e6:,.1f}M train tokens)")
            else:
                print(f"encoding {name} ...")
                meta["encode"][name] = encode_source(name, tok, seen)
            json.dump(meta, open(meta_path, "w"), indent=2)  # save after every source

    if args.stage in ("mix", "all"):
        for f in os.listdir(OUT):  # remove shards from any previous mix
            if f.startswith(("pretrain_train_", "pretrain_val_")):
                os.remove(os.path.join(OUT, f))
        plan, val_info, train_info = mix(args.sources, parse_kv(args.repeat, int), parse_kv(args.cap, int))
        meta.update(mix_plan=plan, val_shards=val_info, train_shards=train_info,
                    shard_tokens=SHARD_TOKENS, seed=SEED)
        json.dump(meta, open(meta_path, "w"), indent=2)
        print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
