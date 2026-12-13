"""Evaluation helpers shared by train.py (Phase 3) and eval.py (Phase 5).

- val_loss:        average loss over the first N fixed batches of a token array (comparable across steps)
- blimp_accuracy:  grammar test; a pair passes when log p(good sentence) > log p(bad sentence),
                   scored with a masked loss over the sentence tokens.
- sample_texts:    a few short generations to eyeball progress
"""
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

EOT_ID, PAD_ID = 0, 1


@torch.no_grad()
def val_loss(model, tokens: np.ndarray, batch_size: int, n_batches: int, device: str) -> float:
    T = model.cfg.block_size
    n = min(n_batches, (len(tokens) - 1) // (batch_size * T))
    total = 0.0
    for i in range(n):
        start = i * batch_size * T
        buf = torch.from_numpy(tokens[start:start + batch_size * T + 1].astype(np.int64))
        x, y = buf[:-1].view(batch_size, T).to(device), buf[1:].view(batch_size, T).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        total += loss.item()
    return total / max(n, 1)


def load_blimp(path: str = "eval_data/blimp.jsonl", per_test: int | None = None) -> list[dict]:
    """All BLiMP pairs, or the first `per_test` pairs of each of the 67 tests (fixed subset)."""
    counts, pairs = defaultdict(int), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if per_test is None or counts[row["uid"]] < per_test:
                counts[row["uid"]] += 1
                pairs.append(row)
    return pairs


@torch.no_grad()
def sentence_logprobs(model, tokenizer, sentences: list[str], device: str, batch_size: int = 128) -> list[float]:
    """Total log-probability of each sentence, given a leading <|endoftext|> (how documents start)."""
    encoded = [[EOT_ID] + tokenizer.encode(s).ids for s in sentences]
    out = []
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i:i + batch_size]
        L = max(len(e) for e in chunk)
        ids = torch.full((len(chunk), L), PAD_ID, dtype=torch.long)
        for j, e in enumerate(chunk):
            ids[j, :len(e)] = torch.tensor(e)
        ids = ids.to(device)
        x, y = ids[:, :-1], ids[:, 1:]
        mask = torch.zeros_like(y, dtype=torch.bool)
        for j, e in enumerate(chunk):
            mask[j, :len(e) - 1] = True
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, _ = model(x)
        logp = F.log_softmax(logits.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        out += (logp * mask).sum(dim=1).tolist()
    return out


def blimp_accuracy(model, tokenizer, pairs: list[dict], device: str) -> tuple[float, dict]:
    """Overall accuracy and accuracy per BLiMP field (syntax, morphology, semantics, ...)."""
    good = sentence_logprobs(model, tokenizer, [p["good"] for p in pairs], device)
    bad = sentence_logprobs(model, tokenizer, [p["bad"] for p in pairs], device)
    per_field = defaultdict(list)
    for p, g, b in zip(pairs, good, bad):
        per_field[p["field"]].append(g > b)
    overall = sum(g > b for g, b in zip(good, bad)) / len(pairs)
    return overall, {f: sum(v) / len(v) for f, v in sorted(per_field.items())}


@torch.no_grad()
def sample_texts(model, tokenizer, prompts: list[str], device: str, max_new_tokens: int = 60,
                 temperature: float = 0.8, top_k: int = 50, seed: int = 42) -> list[str]:
    gen = torch.Generator(device=device).manual_seed(seed)
    texts = []
    for prompt in prompts:
        idx = torch.tensor([[EOT_ID] + tokenizer.encode(prompt).ids], device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k,
                                 stop_ids=[EOT_ID], generator=gen)
        texts.append(tokenizer.decode(out[0, 1:].tolist()))
    return texts
