"""HellaSwag (validation, 10,042 examples), scored completion-style: each of the 4 endings is
appended to the context and the model picks the ending with the lowest loss. acc uses the total
loss, acc_norm the average loss per ending token.
Reference (completion style): GPT-2 124M acc 28.6%, acc_norm 29.6%. Chance is 25%.

Usage (from the project root):
    The GitHub copy (rowanz/hellaswag) now returns 404; the same 10,042 examples come from Hugging Face:
    curl -L -o raw/hellaswag/validation.parquet https://huggingface.co/datasets/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet
    (then convert to raw/hellaswag/hellaswag_val.jsonl with fields ctx, endings, label)
    python tools/hellaswag.py runs/medium/final.pt runs/sft/final.pt
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ModelConfig  # noqa: E402
from data.common import clean  # noqa: E402
from model import GPT  # noqa: E402

DATA = os.path.join("raw", "hellaswag", "hellaswag_val.jsonl")
EOT, PAD = 0, 1


def render(tok, ex):
    ctx = [EOT] + tok.encode(clean(ex["ctx"])).ids
    rows = []
    for end in ex["endings"]:
        end_ids = tok.encode(" " + clean(end)).ids  # the ending continues the sentence after a space
        rows.append((ctx + end_ids, len(ctx)))
    return rows, int(ex["label"])


@torch.no_grad()
def evaluate(model, tok, examples, device, batch_examples=32):
    T = model.cfg.block_size
    correct = correct_norm = 0
    for i in range(0, len(examples), batch_examples):
        batch = [render(tok, ex) for ex in examples[i:i + batch_examples]]
        rows = [(ids[-T - 1:], max(1, start - max(0, len(ids) - T - 1))) for r, _ in batch for ids, start in r]
        L = max(len(ids) for ids, _ in rows)
        ids_t = torch.full((len(rows), L), PAD, dtype=torch.long)
        mask = torch.zeros((len(rows), L), dtype=torch.bool)
        for j, (ids, start) in enumerate(rows):
            ids_t[j, :len(ids)] = torch.tensor(ids)
            mask[j, start:len(ids)] = True  # ending tokens only
        ids_t, mask = ids_t.to(device), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, _ = model(ids_t[:, :-1])
        losses = F.cross_entropy(logits.float().transpose(1, 2), ids_t[:, 1:], reduction="none")
        m = mask[:, 1:].float()
        total = (losses * m).sum(1).view(-1, 4)
        avg = total / m.sum(1).view(-1, 4)
        labels = torch.tensor([label for _, label in batch], device=device)
        correct += (total.argmin(1) == labels).sum().item()
        correct_norm += (avg.argmin(1) == labels).sum().item()
    return correct / len(examples), correct_norm / len(examples)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N examples only (quick test)")
    args = ap.parse_args()
    examples = [json.loads(line) for line in open(DATA, encoding="utf-8")][:args.limit]
    tok = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    for path in args.weights:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = GPT(ModelConfig(**ck["config"])).to(args.device).eval()
        model.load_state_dict(ck["model"])
        t0 = time.time()
        acc, acc_norm = evaluate(model, tok, examples, args.device)
        print(f"{path}: HellaSwag {len(examples):,} examples | acc {acc:.2%} | acc_norm {acc_norm:.2%} | "
              f"{time.time() - t0:.0f}s", flush=True)
        out = os.path.join(os.path.dirname(path), f"hellaswag_{os.path.splitext(os.path.basename(path))[0]}.json")
        json.dump({"weights": path, "examples": len(examples), "acc": acc, "acc_norm": acc_norm}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
