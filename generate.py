"""Phase 6: plain text completion. The model continues whatever text you give it.

By default this uses the pretrained base model (runs/medium/final.pt), which never saw the chat format
and simply writes on, like the stories and articles it was trained on.

Usage (from the project root):
    python generate.py "Once upon a time"
    python generate.py "The moon is" --n 3 --max-new-tokens 80
    python generate.py "Once upon a time" --weights runs/sft_v4/final.pt --temp 0.9 --seed 1
"""
import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

from chat_format import EOT
from chat import load


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--weights", default=os.path.join("runs", "medium", "final.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=1, help="how many different continuations")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    model = load(args.weights, args.device)
    prompt_ids = [EOT] + tok.encode(args.prompt).ids  # pretraining documents start with <|endoftext|>
    on_gpu = args.device == "cuda"
    for i in range(args.n):
        if args.n > 1:
            print(f"--- {i + 1} ---")
        print(args.prompt, end="", flush=True)
        new, shown = [], ""
        with torch.autocast(device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu):
            for token in model.stream(prompt_ids, args.max_new_tokens, temperature=args.temp, top_p=args.top_p,
                                      repetition_penalty=args.repetition_penalty, stop_ids=(EOT,)):
                if token == EOT:  # the model decided the document is finished
                    break
                new.append(token)
                text = tok.decode(new)
                if text.endswith("�"):
                    continue
                print(text[len(shown):], end="", flush=True)
                shown = text
        print("\n")


if __name__ == "__main__":
    main()
