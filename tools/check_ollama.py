"""Check that the Ollama model (export_gguf.py -> ollama create) behaves exactly like our PyTorch model.

Both answer the same prompts with greedy decoding (always the most likely token, no repetition penalty),
so any difference in tokenization, weights, RoPE layout or chat template shows up as different text.
The PyTorch side uses the same F16-rounded weights as the GGUF file and computes in float32.

Usage: python tools/check_ollama.py [--model ray] [--weights runs/sft_v4/final.pt]
Needs a running Ollama server (ollama serve) with the model created from exports/Modelfile.
"""
import argparse
import json
import os
import sys
import urllib.request

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chat import load  # noqa: E402
from chat_format import DEFAULT_SYSTEM, END, EOT, encode_chat  # noqa: E402

PROMPTS = [
    "Hi!",
    "What is your name?",
    "Don't worry, I'm \"fine\" today.",
    "I have 3 cats and 12 dogs. How many pets is that?",
    "Can you tell me a short story about a fox?",
    "How do I make hot chocolate?",
    "What's the capital of France?",
    "Write a short poem about the rain.",
]


def ollama_chat(model, prompt, max_tokens, host):
    body = {"model": model, "stream": False,
            "messages": [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0, "num_predict": max_tokens, "seed": 0}}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out["message"]["content"], out.get("prompt_eval_count"), out.get("eval_count")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ray")
    ap.add_argument("--weights", default=os.path.join("runs", "sft_v4", "final.pt"))
    ap.add_argument("--max-tokens", type=int, default=60)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    model = load(args.weights, "cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        for p in model.parameters():  # use the same F16 rounding as the GGUF file
            p.copy_(p.half().float())
    same = 0
    for prompt in PROMPTS:
        ids = encode_chat(tok, [("user", prompt)], DEFAULT_SYSTEM)
        new = []
        for t in model.stream(ids, args.max_tokens, temperature=0, stop_ids=(END, EOT)):
            if t in (END, EOT):
                break
            new.append(t)
        ours = tok.decode(new).strip()
        theirs, n_prompt, n_gen = ollama_chat(args.model, prompt, args.max_tokens, args.host)
        theirs = theirs.strip()
        prefix = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        match = ours == theirs
        same += match
        print(f"{'SAME' if match else 'DIFF'} | {prompt!r}")
        print(f"   prompt tokens: ours {len(ids)}, Ollama {n_prompt} | reply tokens: ours {len(new)}, Ollama {n_gen}")
        print(f"   pytorch: {ours[:160]!r}")
        if not match:
            print(f"   ollama : {theirs[:160]!r}")
            print(f"   first difference at character {prefix}")
    print(f"\n{same}/{len(PROMPTS)} replies identical")


if __name__ == "__main__":
    main()
