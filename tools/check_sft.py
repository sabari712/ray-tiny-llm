"""Phase 4 check: does the fine-tuned model answer in the chat format and stop at <|end|>?

Asks a fixed set of prompts several times each (different random seeds) with a generous length limit,
then reports the stop rate, reply length, repetition and a few task-confusion patterns, and saves every
reply for reading.

Usage (from the project root):
    python tools/check_sft.py runs/sft/final.pt
    python tools/check_sft.py runs/sft/final.pt --samples 1 --max-new-tokens 120 --device cpu   # quick
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chat_format import reply  # noqa: E402
from config import ModelConfig  # noqa: E402
from model import GPT  # noqa: E402

PROMPTS = {
    "greeting": ["Hi!", "Hello, how are you today?", "Good morning!"],
    "identity": ["What is your name?", "Who made you?", "Are you a human?"],
    "small talk": ["I just got a new puppy!", "I feel a bit sad today.", "What do you like to do for fun?",
                   "It's raining here today."],
    "simple facts": ["What color is the sky?", "Why do we need to sleep?", "How many legs does a spider have?",
                     "What do plants need to grow?"],
    "advice": ["What should I eat for breakfast?", "How can I make new friends?", "I can't fall asleep. Any tips?"],
    "creative": ["Can you tell me a short story about a cat?", "Write a short poem about the sea."],
    "explain": ["Can you explain what a rainbow is?"],
}
CONFUSION = {
    "rewrite": re.compile(r"revised version|here's a rewrite|edited version|improved version", re.I),
    "as an AI": re.compile(r"\bas an ai\b|real-time capabilities|i don't have (the )?(ability|capabilit)", re.I),
}


def repeated_4grams(text):
    words = text.lower().split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**(ck.get("config") or ck["model_config"]))).to(args.device).eval()
    model.load_state_dict(ck["model"])
    tok = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    t0 = time.time()

    rows = []
    for category, prompts in PROMPTS.items():
        for prompt in prompts:
            for s in range(args.samples):
                gen = torch.Generator(device=args.device).manual_seed(1000 + s)
                text, stopped = reply(model, tok, [("user", prompt)], args.device, max_new_tokens=args.max_new_tokens,
                                      temperature=args.temperature, generator=gen)
                rows.append({"category": category, "prompt": prompt, "seed": s, "reply": text, "stopped": stopped,
                             "tokens": len(tok.encode(text).ids), "rep4": repeated_4grams(text),
                             **{k: bool(rx.search(text)) for k, rx in CONFUSION.items()}})

    n = len(rows)
    stop_rate = np.mean([r["stopped"] for r in rows])
    print(f"{n} replies ({len(sum(PROMPTS.values(), []))} prompts x {args.samples}), "
          f"max {args.max_new_tokens} new tokens, temperature {args.temperature}, {time.time() - t0:.0f}s\n")
    print(f"stopped with <|end|>:   {stop_rate:.0%}")
    print(f"reply length (tokens):  median {np.median([r['tokens'] for r in rows]):.0f}, "
          f"90th pct {np.percentile([r['tokens'] for r in rows], 90):.0f}")
    print(f"repeated 4-grams:       {np.mean([r['rep4'] for r in rows]):.1%} on average")
    for k in CONFUSION:
        print(f"'{k}' replies:{' ' * (13 - len(k))}{np.mean([r[k] for r in rows]):.0%}")
    print("\nby category (stop rate):")
    for c in PROMPTS:
        rs = [r for r in rows if r["category"] == c]
        print(f"  {c:13s} {np.mean([r['stopped'] for r in rs]):.0%}")
    print("\nfirst reply per prompt:")
    for r in rows:
        if r["seed"] == 0:
            flag = "" if r["stopped"] else "  [no end]"
            print(f"  USER: {r['prompt']}\n  RAY:  {r['reply'][:300].replace(chr(10), ' / ')}{flag}\n")

    out = os.path.join(os.path.dirname(args.weights), f"check_{os.path.splitext(os.path.basename(args.weights))[0]}.json")
    json.dump({"weights": args.weights, "stop_rate": float(stop_rate), "replies": rows}, open(out, "w"), indent=2)
    print(f"saved all replies to {out}")


if __name__ == "__main__":
    main()
