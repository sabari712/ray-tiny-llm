"""Phase 6: talk to Ray in the terminal.

Usage (from the project root):
    python chat.py                                  # Ray v4, runs/sft_v4/final.pt
    python chat.py --weights runs/sft_v2/final.pt   # another version
    python chat.py --stats                          # show tokens and speed after each reply
    python chat.py --no-filter                      # start with the safety filter off

Replies stream word by word. Ray remembers the conversation; when it no longer fits in its 512-token
context, the oldest turns are dropped (the system prompt is kept).

A keyword safety filter (safety.py) reads each message before Ray does. Clearly harmful requests ("how do I
steal a car?") get a fixed polite reply instead of a model reply, and messages about self-harm get a
supportive one; a note under the reply says the filter answered. It only checks your messages, not Ray's.
Commands:
    /reset            forget the conversation
    /temp 0.5         sampling temperature (lower = safer and more repetitive, higher = more creative)
    /system <text>    set the system prompt; "/system" shows it, "/system none" removes it
    /filter on|off    turn the safety filter on or off; "/filter" shows whether it is on
    /help             list the commands
    /quit             leave (Ctrl+C or Ctrl+D also work)
"""
import argparse
import os
import random
import sys
import time

import torch
from tokenizers import Tokenizer

from chat_format import DEFAULT_SYSTEM, END, EOT, encode_chat
from config import ModelConfig
from model import GPT
from safety import check as safety_check

DEFAULT_WEIGHTS = os.path.join("runs", "sft_v4", "final.pt")
HELP = """Commands:
  /reset            forget the conversation
  /temp 0.5         set the temperature (now {temp})
  /system <text>    set the system prompt ("/system" shows it, "/system none" removes it)
  /filter on|off    turn the safety filter on or off (now {filter})
  /help             show this list
  /quit             leave"""


def load(weights, device):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ck["config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


def fit_history(tok, history, system, budget):
    """Drop the oldest exchanges until the prompt fits in `budget` tokens. Returns (ids, turns dropped)."""
    dropped = 0
    ids = encode_chat(tok, history, system)
    while len(ids) > budget and len(history) > 1:
        del history[:2]  # one user message and Ray's reply
        dropped += 1
        ids = encode_chat(tok, history, system)
    if len(ids) > budget:  # a single message longer than the whole context: keep its end
        head = encode_chat(tok, [], system)[:-1]
        ids = head + ids[-(budget - len(head)):]
    return ids, dropped


def stream_reply(model, tok, ids, args, device):
    """Print Ray's reply as it is generated. Returns (text, tokens generated, stopped)."""
    new = []
    shown = ""
    stopped = False
    on_gpu = device == "cuda"
    with torch.autocast(device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu):
        for token in model.stream(ids, args.max_new_tokens, temperature=args.temp, top_p=args.top_p,
                                  repetition_penalty=args.repetition_penalty, stop_ids=(END, EOT)):
            if token in (END, EOT):
                stopped = True
                break
            new.append(token)
            text = tok.decode(new).lstrip()
            if text.endswith("�"):  # half of a multi-byte character: wait for the rest
                continue
            print(text[len(shown):], end="", flush=True)
            shown = text
    text = tok.decode(new).strip()
    print(text[len(shown):] if text.startswith(shown) else "", end="")
    return text, len(new), stopped


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stats", action="store_true", help="show tokens and speed after each reply")
    ap.add_argument("--no-filter", action="store_true", help="start with the keyword safety filter off")
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    model = load(args.weights, args.device)
    system = args.system
    history = []
    use_filter = not args.no_filter
    rng = random.Random(args.seed)  # picks between the filter's fixed replies
    print(f"Ray ({model.num_params() / 1e6:.1f}M parameters, {args.weights}) on {args.device}. "
          f"Safety filter {'on' if use_filter else 'off'}. Type /help for commands, /quit to leave.\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            cmd, _, rest = user.partition(" ")
            rest = rest.strip()
            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/reset":
                history.clear()
                print("(conversation forgotten)\n")
            elif cmd == "/temp":
                try:
                    args.temp = max(0.0, float(rest))
                    print(f"(temperature {args.temp})\n")
                except ValueError:
                    print(f"(temperature is {args.temp}; use e.g. /temp 0.5)\n")
            elif cmd == "/system":
                if not rest:
                    print(f"(system prompt: {system!r})\n")
                else:
                    system = None if rest.lower() == "none" else rest
                    history.clear()
                    print(f"(system prompt {'removed' if system is None else 'set'}; conversation forgotten)\n")
            elif cmd == "/filter":
                if rest.lower() in ("on", "off"):
                    use_filter = rest.lower() == "on"
                    print(f"(safety filter {rest.lower()})\n")
                elif not rest:
                    print(f"(safety filter is {'on' if use_filter else 'off'}; use /filter on or /filter off)\n")
                else:
                    print("(use /filter on or /filter off)\n")
            elif cmd == "/help":
                print(HELP.format(temp=args.temp, filter="on" if use_filter else "off") + "\n")
            else:
                print("(unknown command; type /help)\n")
            continue

        verdict = safety_check(user, rng) if use_filter else None
        if verdict:  # answered by the filter; the exchange still goes into the history
            print(f"Ray: {verdict.reply}\n(answered by the safety filter: {verdict.category.replace('_', '-')})\n")
            history += [("user", user), ("assistant", verdict.reply)]
            continue

        history.append(("user", user))
        ids, dropped = fit_history(tok, history, system, model.cfg.block_size - args.max_new_tokens)
        if dropped:
            print(f"(forgot the oldest {dropped} exchange{'s' if dropped > 1 else ''} to make room)")
        print("Ray: ", end="", flush=True)
        t0 = time.time()
        try:
            text, n, stopped = stream_reply(model, tok, ids, args, args.device)
        except KeyboardInterrupt:  # Ctrl+C stops the reply, not the chat; the question is forgotten
            history.pop()
            print(" [stopped]\n")
            continue
        if not stopped and n >= args.max_new_tokens:
            print(" [...]", end="")
        print("\n")
        if args.stats:
            dt = time.time() - t0
            print(f"({n} tokens in {dt:.1f}s, {n / max(dt, 1e-6):.0f} tokens/s; "
                  f"context {len(ids) + n}/{model.cfg.block_size})\n")
        history.append(("assistant", text))


if __name__ == "__main__":
    main()
