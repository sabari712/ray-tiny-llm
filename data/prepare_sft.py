"""Phase 4b: build the chat fine-tuning (SFT) dataset in tokenized/sft/.

Usage (from the project root, after data/download_sft.py):
    python data/prepare_sft.py --name Ray                                   # v1 recipe -> tokenized/sft/
    python data/prepare_sft.py --name Ray --recipe v2 --out tokenized/sft_v2  # Phase 7 recipe
    python data/prepare_sft.py --name Ray --recipe v3 --out tokenized/sft_v3  # Phase 7 round 2
    python data/prepare_sft.py --name Ray --recipe v4 --out tokenized/sft_v4  # Phase 7 round 3

Recipe v2 (Phase 7, after the Phase 5 evaluation): drops the rewriting, constraint and role-play sources,
drops any conversation whose replies say "As an AI", "revised version" and similar, keeps only the default
system prompt, caps replies at 200 tokens, adds hand-written refusals (data/refusals.py) and follow-up
practice (data/followups.py), and mixes in ~10% plain pretraining rows (loss on every token) so the model's
general English drifts less.

Recipe v3 (Phase 7 round 2, after v2 refused some ordinary advice questions): same as v2, but the refusal
set is used once instead of three times, and it adds everyday requests answered helpfully, small talk and
short poems (data/helpful.py), and story requests answered with short TinyStories stories (data/stories.py).
Recipe v4 (round 3) is v3 with the refusal set used twice: v3 helped well but declined harmful requests less.

Each conversation becomes token ids in this format (no newlines between the parts):
    <|endoftext|>[<|system|>S<|end|>]<|user|>U<|end|><|assistant|>A<|end|><|user|>...<|assistant|>A<|end|>
Loss mask = 1 only on assistant reply tokens and their closing <|end|>, so the model learns to answer
and to stop, not to imitate the user. Conversations are shuffled and packed (never split) into rows of
block_size + 1 tokens; leftover space is <|pad|> with mask 0.

Outputs: {train,val}_ids.npy (uint16, shape [rows, 513]), {train,val}_mask.npy (uint8, same shape),
val_<source>_{ids,mask}.npy per source, meta.json (counts, drop reasons), preview.txt (formatted examples).
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.common import SPECIAL_TOKENS, clean  # noqa: E402
from data.followups import followup_conversations  # noqa: E402
from data.helpful import helpful_conversations  # noqa: E402
from data.identity import identity_conversations  # noqa: E402
from data.refusals import refusal_conversations  # noqa: E402
from data.stories import story_conversations  # noqa: E402

RAW = os.path.join("raw", "sft")
PRETRAIN_REPLAY = os.path.join("tokenized", "pretrain_train_000012.npy")
TOKENIZER = os.path.join("tokenizer", "tokenizer.json")
EOT, PAD, USER, ASSISTANT, SYSTEM, END = range(6)
ROLE_ID = {"user": USER, "assistant": ASSISTANT, "system": SYSTEM}
DEFAULT_SYSTEM = "You are a friendly assistant."

# Content a 43M model trained on simple English can't learn from: code, maths notation, links, markup.
_REJECT = re.compile(r"```|\$|\\\(|\\\[|\\frac|\\begin|https?://|www\.|<[a-zA-Z/]|[{}]|\|\s*-{3}|^\s*import\s",
                     re.MULTILINE)
_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)
# v2: replies that taught Ray v1 the wrong habits (Phase 5): refusing as "an AI", rewriting the user's message,
# letter templates. A conversation with any such reply is dropped.
_BAD_REPLY = re.compile(r"\bas an AI\b|\bas a (large )?language model\b|\bI(?:'m| am) (?:just )?an? (?:large )?language model"
                        r"|\bAI language model\b|revised version|rewritten version|edited version|improved version"
                        r"|here'?s a (?:rewrite|revision|polished)|\[(?:Your )?Name\]|\[Recipient", re.IGNORECASE)


def tidy(text: str) -> str:
    text = clean(text)
    text = text.replace("**", "").replace("__", "")
    return _HEADING.sub("", text).strip()


def rejected(text: str) -> str | None:
    if not text:
        return "empty"
    if _REJECT.search(text):
        return "code/math/markup"
    if sum(ord(c) > 127 for c in text) > 0.005 * len(text):
        return "non-ascii"
    if sum(c.isdigit() for c in text) > 0.08 * len(text):
        return "numbers"
    return None


# --------------------------------------------------------------------------- readers
# Each yields (conversation, split_key); a conversation is a list of (role, text) with raw text.

def read_messages_parquet(pattern, filt=None):
    for path in sorted(glob.glob(pattern)):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                if filt and not filt(row):
                    continue
                yield [(m["role"], m["content"]) for m in row["messages"]]


def read_everyday(split):
    name = "train_sft" if split == "train" else "test_sft"
    yield from read_messages_parquet(os.path.join(RAW, "everyday", "data", f"{name}-*.parquet"))


def read_smol(source):
    """One sub-source of smol-smoltalk (the SmolTalk mix cut down for models under 1B parameters)."""
    yield from read_messages_parquet(os.path.join(RAW, "smol-smoltalk", "data", "train-*.parquet"),
                                     lambda r: r["source"] == source)


def read_systemchats():
    yield from read_messages_parquet(os.path.join(RAW, "smoltalk", "data", "systemchats-30k", "*.parquet"))


def read_oasst():
    """One conversation per English root prompt: follow the top-ranked assistant reply at every level."""
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "oasst2", "data", "*.parquet"))):
        rows += pq.read_table(path, columns=["message_id", "parent_id", "text", "role", "lang", "rank",
                                             "deleted", "review_result"]).to_pylist()
    ok = {r["message_id"]: r for r in rows
          if r["lang"] == "en" and not r["deleted"] and r["review_result"] is not False}
    children = defaultdict(list)
    for r in ok.values():
        if r["parent_id"] in ok:
            children[r["parent_id"]].append(r)
    for root in (r for r in ok.values() if r["parent_id"] is None and r["role"] == "prompter"):
        conv, node = [("user", root["text"])], root
        while True:
            replies = [c for c in children[node["message_id"]] if c["role"] == "assistant"]
            ranked = [c for c in replies if c["rank"] is not None]
            if not ranked:
                break
            best = min(ranked, key=lambda c: c["rank"])
            conv.append(("assistant", best["text"]))
            follow = [c for c in children[best["message_id"]] if c["role"] == "prompter"]
            if not follow:
                break
            node = follow[0]
            conv.append(("user", node["text"]))
        yield conv


# (name, reader for train+val pool, reader for a separate val set or None, max assistant tokens per reply,
#  max conversations kept, upsample factor for train)
SOURCES_V1 = [
    ("everyday", lambda: read_everyday("train"), lambda: read_everyday("test"), 10_000, None, 3),
    ("magpie", lambda: read_smol("smol-magpie-ultra-short"), None, 256, 25_000, 1),
    ("openhermes", lambda: read_smol("openhermes-50k"), None, 256, 8_000, 1),
    ("constraints", lambda: read_smol("smol-contraints"), None, 256, 4_000, 1),
    ("rewrite", lambda: read_smol("smollm-rewrite-30k"), None, 256, 2_000, 1),
    ("systemchats", read_systemchats, None, 256, 6_000, 1),
    ("oasst", read_oasst, None, 256, None, 1),
]
SOURCES_V2 = [
    ("everyday", lambda: read_everyday("train"), lambda: read_everyday("test"), 10_000, None, 4),
    ("magpie", lambda: read_smol("smol-magpie-ultra-short"), None, 200, 20_000, 1),
    ("openhermes", lambda: read_smol("openhermes-50k"), None, 200, 8_000, 1),
    ("oasst", read_oasst, None, 200, None, 1),
]
# recipe -> (sources, strict filters, hand-written sets as (name, conversations function, upsample))
RECIPES = {
    "v1": (SOURCES_V1, False, [("identity", identity_conversations, 2)]),
    "v2": (SOURCES_V2, True, [("identity", identity_conversations, 2),
                              ("refusals", lambda name, seed: refusal_conversations(seed), 3),
                              ("followups", lambda name, seed: followup_conversations(seed), 2)]),
    "v3": (SOURCES_V2, True, [("identity", identity_conversations, 2),
                              ("refusals", lambda name, seed: refusal_conversations(seed), 1),
                              ("followups", lambda name, seed: followup_conversations(seed), 2),
                              ("helpful", lambda name, seed: helpful_conversations(seed), 2),
                              ("stories", lambda name, seed: story_conversations(seed), 1)]),
}
RECIPES["v4"] = (SOURCES_V2, True, [(n, f, 2 if n == "refusals" else k) for n, f, k in RECIPES["v3"][2]])


def strict_reason(conv):
    """v2 filter: None if the conversation is fine, else why it is dropped."""
    for role, text in conv:
        if role == "system" and text.strip() != DEFAULT_SYSTEM:
            return "role-play system prompt"
        if role in ("assistant", "gpt") and _BAD_REPLY.search(text):
            return "as-an-AI/rewrite reply"
    return None


# --------------------------------------------------------------------------- encoding

class Encoder:
    def __init__(self, path, block_size):
        self.tok = Tokenizer.from_file(path)
        for i, t in enumerate(SPECIAL_TOKENS):
            assert self.tok.token_to_id(t) == i, f"special token {t} should have id {i}"
        self.max_len = block_size  # one conversation incl. its leading EOT fits in block_size + 1

    def encode(self, conv, max_reply, rng, content_filter=True):
        """conv: list of (role, raw text). Returns (ids, mask, n_assistant_turns) or (None, reason).
        content_filter=False skips the code/number/non-ASCII checks (for our own hand-written sets)."""
        msgs = []
        for role, text in conv:
            role = {"human": "user", "gpt": "assistant", "prompter": "user"}.get(role, role)
            if role not in ROLE_ID:
                return None, f"role:{role}"
            text = tidy(text)
            reason = rejected(text) if content_filter else (None if text else "empty")
            if reason:
                return None, reason
            msgs.append((role, text))
        system = None
        if msgs and msgs[0][0] == "system":
            system = msgs.pop(0)[1]
        elif rng.random() < 0.5:
            system = DEFAULT_SYSTEM  # half of the plain conversations carry the default system prompt
        if not msgs or msgs[0][0] != "user":
            return None, "bad order"
        ids, mask = [EOT], [0]
        if system:
            ids += [SYSTEM] + self.tok.encode(system).ids + [END]
            mask += [0] * (len(ids) - len(mask))
        turns, i = 0, 0
        while i + 1 < len(msgs):
            (r1, u), (r2, a) = msgs[i], msgs[i + 1]
            if r1 != "user" or r2 != "assistant":
                break
            u_ids, a_ids = self.tok.encode(u).ids, self.tok.encode(a).ids
            if len(a_ids) > max_reply:
                break
            pair_ids = [USER] + u_ids + [END, ASSISTANT] + a_ids + [END]
            pair_mask = [0] * (len(u_ids) + 3) + [1] * (len(a_ids) + 1)
            if len(ids) + len(pair_ids) > self.max_len + 1:
                break
            ids += pair_ids
            mask += pair_mask
            turns += 1
            i += 2
        if turns == 0:
            first_reply = len(self.tok.encode(msgs[1][1]).ids) if len(msgs) > 1 else 0
            return None, "reply too long" if first_reply > max_reply else "too long"
        return (ids, mask, turns), None


def pack(examples, row_len, rng, window=256):
    """Pack whole conversations into rows of row_len tokens. Each conversation goes into the fullest of
    the last `window` open rows that still has room (best fit), so little space is left as padding."""
    rng.shuffle(examples)
    rows, free = [], []  # rows: [ids, mask]; free: remaining space of each row
    for ids, mask in examples:
        start = max(0, len(rows) - window)
        best = None
        for j in range(start, len(rows)):
            if free[j] >= len(ids) and (best is None or free[j] < free[best]):
                best = j
        if best is None:
            rows.append([[], []])
            free.append(row_len)
            best = len(rows) - 1
        rows[best][0] += ids
        rows[best][1] += mask
        free[best] -= len(ids)
    order = list(range(len(rows)))
    rng.shuffle(order)
    ids_arr = np.full((len(rows), row_len), PAD, dtype=np.uint16)
    mask_arr = np.zeros((len(rows), row_len), dtype=np.uint8)
    for out_i, j in enumerate(order):
        n = len(rows[j][0])
        ids_arr[out_i, :n] = rows[j][0]
        mask_arr[out_i, :n] = rows[j][1]
    return ids_arr, mask_arr


def render(tok, ids, mask):
    """Readable view of one conversation; the trained (masked-in) part is wrapped in [[ ]]."""
    out, inside = [], False
    for t, m in zip(ids, mask):
        if m and not inside:
            out.append("[[")
            inside = True
        if not m and inside:
            out.append("]]")
            inside = False
        out.append(SPECIAL_TOKENS[t] if t < len(SPECIAL_TOKENS) else tok.decode([t]))
    return "".join(out) + ("]]" if inside else "")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="the model's name for the identity conversations")
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--val-percent", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--recipe", default="v1", choices=list(RECIPES))
    ap.add_argument("--out", default=os.path.join("tokenized", "sft"))
    ap.add_argument("--replay", type=float, default=None,
                    help="extra plain pretraining rows as a fraction of chat rows (default: 0 for v1, 0.1 otherwise)")
    args = ap.parse_args()
    OUT = args.out
    sources, strict, handwritten = RECIPES[args.recipe]
    replay = args.replay if args.replay is not None else (0.0 if args.recipe == "v1" else 0.1)

    rng = random.Random(args.seed)
    enc = Encoder(TOKENIZER, args.block_size)
    os.makedirs(OUT, exist_ok=True)
    train, val, stats, previews = [], defaultdict(list), {}, []

    def add(source, conv, max_reply, st, split, upsample, content_filter=True):
        (res, reason) = enc.encode(conv, max_reply, rng, content_filter)
        if res is None:
            st["dropped"][reason] += 1
            return False
        ids, mask, turns = res
        st[f"{split}_convs"] += 1
        st[f"{split}_tokens"] += len(ids)
        st[f"{split}_trained_tokens"] += sum(mask)
        st["turns"] += turns
        if split == "train":
            train.extend([(ids, mask)] * upsample)
        else:
            val[source].append((ids, mask))
        if st["kept"] < 3:
            previews.append(f"--- {source} ({split})\n{render(enc.tok, ids, mask)}\n")
        st["kept"] += 1
        return True

    seen = set()
    for source, reader, val_reader, max_reply, cap, upsample in sources:
        st = Counter()
        st["dropped"] = Counter()
        candidates = list(reader())
        rng.shuffle(candidates)
        for conv in candidates:
            if cap and st["train_convs"] + st["val_convs"] >= cap:
                st["dropped"]["over cap"] += 1
                continue
            prompt = "\n".join(t.strip().lower() for r, t in conv if r != "assistant")
            key = hashlib.blake2b(prompt.encode(), digest_size=8).digest()
            if key in seen:
                st["dropped"]["duplicate"] += 1
                continue
            seen.add(key)
            if strict and (why := strict_reason(conv)):
                st["dropped"][why] += 1
                continue
            is_val = val_reader is None and int.from_bytes(key[:4], "little") % 10_000 < args.val_percent * 100
            add(source, conv, max_reply, st, "val" if is_val else "train", upsample)
        if val_reader:
            for conv in val_reader():
                if strict and strict_reason(conv):
                    continue
                add(source, conv, max_reply, st, "val", 1)
        st["dropped"] = dict(st["dropped"].most_common())
        stats[source] = dict(st)
        print(f"[{source}] read {len(candidates):,} | kept train {st['train_convs']:,} (x{upsample}) "
              f"val {st['val_convs']:,} | train tokens {st['train_tokens'] / 1e6:.2f}M | dropped {st['dropped']}",
              flush=True)

    for source, make, upsample in handwritten:
        st = Counter()
        st["dropped"] = Counter()
        for conv in make(args.name, seed=args.seed):
            add(source, conv, 10_000, st, "train", upsample, content_filter=False)
        st["dropped"] = dict(st["dropped"])
        stats[source] = dict(st)
        print(f"[{source}] {st['train_convs']} conversations (x{upsample}), dropped {st['dropped']}"
              + (f", name={args.name!r}" if source == "identity" else ""))

    row_len = args.block_size + 1
    tr_ids, tr_mask = pack(train, row_len, rng)
    if replay > 0:  # plain pretraining text, every token trained, mixed in at random positions
        src = np.load(PRETRAIN_REPLAY, mmap_mode="r")
        n_rep = int(replay * len(tr_ids))
        starts = np.random.default_rng(args.seed).choice((len(src) - row_len) // row_len, n_rep, replace=False) * row_len
        rep_ids = np.stack([np.asarray(src[s:s + row_len]) for s in starts]).astype(np.uint16)
        order = np.random.default_rng(args.seed + 1).permutation(len(tr_ids) + n_rep)
        tr_ids = np.concatenate([tr_ids, rep_ids])[order]
        tr_mask = np.concatenate([tr_mask, np.ones_like(rep_ids, dtype=np.uint8)])[order]
        stats["pretrain_replay"] = {"rows": n_rep, "source": PRETRAIN_REPLAY}
        print(f"[pretrain replay] {n_rep:,} rows of plain text from {PRETRAIN_REPLAY} ({replay:.0%} of chat rows)")
    np.save(os.path.join(OUT, "train_ids.npy"), tr_ids)
    np.save(os.path.join(OUT, "train_mask.npy"), tr_mask)
    all_val = [ex for exs in val.values() for ex in exs]
    va_ids, va_mask = pack(all_val, row_len, rng)
    np.save(os.path.join(OUT, "val_ids.npy"), va_ids)
    np.save(os.path.join(OUT, "val_mask.npy"), va_mask)
    for source, exs in val.items():
        ids_, mask_ = pack(list(exs), row_len, rng)
        np.save(os.path.join(OUT, f"val_{source}_ids.npy"), ids_)
        np.save(os.path.join(OUT, f"val_{source}_mask.npy"), mask_)

    fill = float((tr_ids != PAD).mean())
    meta = {"name": args.name, "recipe": args.recipe, "replay": replay, "block_size": args.block_size, "format": "EOT [SYSTEM s END] (USER u END ASSISTANT a END)+",
            "default_system": DEFAULT_SYSTEM, "train_rows": int(len(tr_ids)), "val_rows": int(len(va_ids)),
            "train_tokens": int(tr_ids.size), "train_trained_tokens": int(tr_mask.sum()), "packing_fill": fill,
            "val_sources": sorted(val), "sources": stats}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    with open(os.path.join(OUT, "preview.txt"), "w", encoding="utf-8") as f:
        f.write("[[ ]] marks the tokens the model is trained to produce.\n\n" + "\n".join(previews))
    print(f"train: {len(tr_ids):,} rows x {row_len} = {tr_ids.size / 1e6:.1f}M tokens "
          f"({tr_mask.sum() / 1e6:.1f}M trained, packing fill {fill:.0%}) | val: {len(va_ids):,} rows "
          f"| wrote {OUT}/")


if __name__ == "__main__":
    main()
