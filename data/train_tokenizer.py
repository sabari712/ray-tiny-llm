"""Phase 1b: train a byte-level BPE tokenizer (8,192 tokens) on a sample matching the data mix.

Usage (from the project root):
    python data/train_tokenizer.py [--sample-mb 300] [--vocab 8192]

Writes tokenizer/tokenizer.json. Special tokens get IDs 0..5 (see data/common.py).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from data.common import SOURCES, SPECIAL_TOKENS  # noqa: E402

MIX = {"tinystories": 0.55, "cosmopedia": 0.30, "simplewiki": 0.15}


def sample_docs(total_chars, stats):
    for name, frac in MIX.items():
        budget, used, n = int(total_chars * frac), 0, 0
        for doc in SOURCES[name]():
            yield doc
            used += len(doc)
            n += 1
            if used >= budget:
                break
        stats[name] = (n, used)


def build_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),  # "2024" -> 2 0 2 4: no vocab spent on numbers
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),  # GPT-2 style splitting
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252; BPE tokens use 'Ġ' etc.
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-mb", type=int, default=300)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", default="tokenizer/tokenizer.json")
    args = ap.parse_args()

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    stats = {}
    t0 = time.time()
    tok.train_from_iterator(sample_docs(args.sample_mb * 1_000_000, stats), trainer=trainer)
    print(f"trained in {time.time() - t0:.0f}s")
    for name, (n, chars) in stats.items():
        print(f"  sample {name:12s} {n:>9,} docs  {chars / 1e6:6.0f}M chars")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tok.save(args.out)

    # quick sanity checks
    assert tok.get_vocab_size() == args.vocab, tok.get_vocab_size()
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    probe = "Hello! How are you today? I'm fine, thank you. In 2024, Lily saw 3 big dogs."
    ids = tok.encode(probe).ids
    assert tok.decode(ids) == probe, tok.decode(ids)
    print(f"saved {args.out}  vocab={tok.get_vocab_size()}")
    print(f"probe: {len(probe)} chars -> {len(ids)} tokens: {[tok.id_to_token(i) for i in ids]}")


if __name__ == "__main__":
    main()
