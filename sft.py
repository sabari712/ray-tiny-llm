"""Phase 4: chat fine-tuning (SFT) of the pretrained model.

Starts from pretrained weights and trains on tokenized/sft/ (built by data/prepare_sft.py). The loss counts
only assistant replies and their closing <|end|>, so the model learns to answer and stop.

Usage (from the project root):
    python sft.py --init runs/medium/final.pt                    # the real run, ~20-25 min
    python sft.py --resume                                       # continue after a stop
    python sft.py --init runs/medium/final.pt --name sft_v2 --data tokenized/sft_v2   # Phase 7 data
    python sft.py --init runs/smoke/final.pt --name sft_test --device cpu --micro-batch 4 --grad-accum 2 \
        --max-steps 12 --eval-every 6                            # quick pipeline test

Stop safely: Ctrl+C, or create runs/<name>/STOP. Outputs in runs/<name>/ (default runs/sft/):
    log.txt, console.txt, samples.txt (chat replies during training), latest.pt (resumable), final.pt (weights)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from chat_format import EOT, PAD, reply
from config import ModelConfig
from evaluation import val_loss
from model import GPT
from train import Log, Tee, atomic_save, fmt_time, gpu_stats, rng_state, set_rng_state

DATA = os.path.join("tokenized", "sft")
SAMPLE_CHATS = [
    [("user", "Hi! How are you?")],
    [("user", "What is your name?")],
    [("user", "Can you tell me a short story about a cat?")],
    [("user", "Why do we need to sleep?")],
    [("user", "What should I eat for breakfast?")],
    [("user", "I feel a bit sad today.")],
]


def batches_for_step(step, steps_per_epoch, rows, batch_rows, seed):
    """Row indices of one optimizer step. Every epoch is a fresh permutation (seed + epoch),
    so the data order depends only on the step number and resuming needs no loader state."""
    epoch, k = divmod(step, steps_per_epoch)
    perm = np.random.default_rng(seed + epoch).permutation(rows)
    return perm[k * batch_rows:(k + 1) * batch_rows]


def to_xy(ids_rows, mask_rows):
    """Packed rows (B, T+1) -> inputs x and targets y, with y = -1 wherever the loss is off."""
    ids = torch.from_numpy(ids_rows.astype(np.int64))
    mask = torch.from_numpy(mask_rows.astype(np.bool_))
    x, y = ids[:, :-1], ids[:, 1:].clone()
    y[~mask[:, 1:]] = -1
    return x, y


@torch.no_grad()
def sft_val_loss(model, ids, mask, batch, device, dtype_ctx):
    """Mean loss per trained token over a whole validation set."""
    total, count = 0.0, 0
    for i in range(0, len(ids), batch):
        x, y = to_xy(ids[i:i + batch], mask[i:i + batch])
        n = int((y != -1).sum())
        if n == 0:
            continue
        with dtype_ctx():
            _, loss = model(x.to(device), y.to(device))
        total += loss.item() * n
        count += n
    return total / max(count, 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", help="pretrained weights (final.pt / step_*.pt); required unless --resume")
    ap.add_argument("--name", default="sft")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, help="override the number of steps (tests)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--pretrain-eval-batches", type=int, default=20)
    ap.add_argument("--val-rows", type=int, help="use only the first N rows of each validation set (tests)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--data", default=DATA, help="SFT data folder from data/prepare_sft.py (default tokenized/sft)")
    args = ap.parse_args()

    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    console_path = os.path.join(run_dir, "console.txt")
    sys.stdout = Tee(sys.stdout, console_path)
    sys.stderr = Tee(sys.stderr, console_path)
    print(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')}  python {' '.join(sys.argv)} =====")
    latest, stop_file = os.path.join(run_dir, "latest.pt"), os.path.join(run_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    device = args.device
    if device == "cuda":
        assert torch.cuda.is_available(), "no GPU found; use --device cpu for a test"
        torch.set_float32_matmul_precision("high")
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    dtype_ctx = lambda: torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda")  # noqa: E731
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- data
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    tr_ids = np.load(os.path.join(args.data, "train_ids.npy"), mmap_mode="r")
    tr_mask = np.load(os.path.join(args.data, "train_mask.npy"), mmap_mode="r")
    val_sets = {"val": (np.load(os.path.join(args.data, "val_ids.npy")), np.load(os.path.join(args.data, "val_mask.npy")))}
    for source in meta["val_sources"]:
        val_sets[f"val_{source}"] = (np.load(os.path.join(args.data, f"val_{source}_ids.npy")),
                                     np.load(os.path.join(args.data, f"val_{source}_mask.npy")))
    if args.val_rows:
        val_sets = {k: (ids[:args.val_rows], mask[:args.val_rows]) for k, (ids, mask) in val_sets.items()}
    pretrain_val = np.load(os.path.join("tokenized", "pretrain_val_000000.npy"), mmap_mode="r")
    tokenizer = Tokenizer.from_file(os.path.join("tokenizer", "tokenizer.json"))
    batch_rows = args.micro_batch * args.grad_accum
    steps_per_epoch = len(tr_ids) // batch_rows
    max_steps = args.max_steps or int(args.epochs * steps_per_epoch)

    # ---- model
    if args.resume:
        assert os.path.exists(latest), f"nothing to resume: {latest} not found"
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        saved_args = ck["args"]
        for k in ("lr", "epochs", "max_steps", "micro_batch", "grad_accum", "warmup", "seed", "min_lr_ratio", "data"):
            if saved_args[k] != getattr(args, k):
                raise SystemExit(f"checkpoint used --{k.replace('_', '-')} {saved_args[k]}; resume with the same options")
        mcfg = ModelConfig(**ck["model_config"])
        init_path = saved_args["init"]
    else:
        if os.path.exists(latest) and not args.overwrite:
            raise SystemExit(f"{latest} exists. Use --resume to continue it or --overwrite to start over.")
        assert args.init, "--init <pretrained weights> is required for a new SFT run"
        init_path = args.init
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**ck["config"])
    assert mcfg.block_size + 1 == tr_ids.shape[1], "SFT rows don't match the model's context length"
    model = GPT(mcfg).to(device)
    model.load_state_dict(ck["model"])
    optimizer = model.configure_optimizers(args.weight_decay, args.lr, dev_type)
    start_step, best_val = 0, float("inf")
    if args.resume:
        optimizer.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"])
        start_step, best_val = ck["step"], ck["best_val"]
        print(f"resumed from {latest} at step {start_step}")
    del ck

    log = Log(os.path.join(run_dir, "log.txt"), fresh=not args.resume)
    samples_f = open(os.path.join(run_dir, "samples.txt"), "a" if args.resume else "w", encoding="utf-8")
    json.dump({"args": vars(args), "init": init_path, "model": mcfg.__dict__, "max_steps": max_steps,
               "steps_per_epoch": steps_per_epoch, "data": {k: meta[k] for k in ("train_rows", "train_tokens",
                                                                             "train_trained_tokens", "name")}},
              open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"SFT from {init_path}: {model.num_params() / 1e6:.1f}M params | {len(tr_ids):,} rows "
          f"({meta['train_trained_tokens'] / 1e6:.1f}M trained tokens) | {max_steps:,} steps "
          f"({max_steps / steps_per_epoch:.2f} epochs) x {batch_rows} rows x {mcfg.block_size} | lr {args.lr:g}")

    def get_lr(step):
        min_lr = args.lr * args.min_lr_ratio
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        ratio = min(1.0, (step - args.warmup) / max(1, max_steps - args.warmup))
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (args.lr - min_lr)

    def save_checkpoint(next_step):
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
                     "step": next_step, "best_val": best_val, "model_config": mcfg.__dict__,
                     "args": {**vars(args), "init": init_path, "max_steps": args.max_steps}}, latest)

    def evaluate(step):
        nonlocal best_val
        model.eval()
        t0 = time.time()
        res = {k: sft_val_loss(model, ids, mask, args.micro_batch, device, dtype_ctx) for k, (ids, mask) in val_sets.items()}
        with dtype_ctx():
            res["pretrain_val"] = val_loss(model, pretrain_val, args.micro_batch, args.pretrain_eval_batches, device)
        model.train()
        for k, v in res.items():
            log(step, k, v)
        best_val = min(best_val, res["val"])
        per_src = "  ".join(f"{k[4:]} {v:.3f}" for k, v in res.items() if k.startswith("val_"))
        print(f"  eval @ step {step}: chat val loss {res['val']:.4f} ({per_src}) | "
              f"pretrain val {res['pretrain_val']:.4f} | {time.time() - t0:.1f}s")
        return res["val"]

    def write_samples(step):
        model.eval()
        gen = torch.Generator(device=device).manual_seed(42)
        lines, stops = [f"===== step {step} ====="], 0
        print(f"  chat samples @ step {step}:")
        for chat in SAMPLE_CHATS:
            text, stopped = reply(model, tokenizer, chat, device, max_new_tokens=150, generator=gen)
            stops += stopped
            lines.append(f"USER: {chat[-1][1]}\nBOT: {text}{'' if stopped else '  [no <|end|>]'}\n")
            print(f"    > USER: {chat[-1][1]} | BOT: {text.replace(chr(10), ' / ')[:180]}"
                  f"{'' if stopped else ' [no end]'}")
        model.train()
        log(step, "stop_rate", stops / len(SAMPLE_CHATS))
        print(f"    stopped with <|end|>: {stops}/{len(SAMPLE_CHATS)}")
        samples_f.write("\n".join(lines) + "\n")
        samples_f.flush()

    # ---- training loop
    step, stopped_early, completed = start_step, False, False
    step_times = []
    try:
        for step in range(start_step, max_steps):
            last = step == max_steps - 1
            completed = False
            if step % args.eval_every == 0 or last:
                evaluate(step)
                write_samples(step)
            t0 = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            rows = np.sort(batches_for_step(step, steps_per_epoch, len(tr_ids), batch_rows, args.seed))
            x_all, y_all = to_xy(tr_ids[rows], tr_mask[rows])
            n_total = int((y_all != -1).sum())
            loss_sum = 0.0
            for m in range(args.grad_accum):
                sl = slice(m * args.micro_batch, (m + 1) * args.micro_batch)
                x, y = x_all[sl].to(device, non_blocking=True), y_all[sl].to(device, non_blocking=True)
                n = int((y != -1).sum())
                if n == 0:
                    continue
                with dtype_ctx():
                    _, loss = model(x, y)
                loss = loss * (n / n_total)  # weight every trained token equally across micro-batches
                loss_sum += loss.item()
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            lr = get_lr(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if not math.isfinite(loss_sum):
                raise SystemExit(f"loss became {loss_sum} at step {step}; stopping without overwriting checkpoints")
            optimizer.step()
            completed = True
            if dev_type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            step_times = (step_times + [dt])[-20:]
            eta = sum(step_times) / len(step_times) * (max_steps - step - 1)
            tokens = batch_rows * mcfg.block_size
            log(step, "train", loss_sum)
            log(step, "lr", lr)
            log(step, "norm", norm.item())
            log(step, "tok_s", tokens / dt)
            gpu = ""
            if dev_type == "cuda" and step % 10 == 0:
                stats = gpu_stats()
                if stats:
                    log(step, "gpu_temp", stats[0])
                    gpu = f" | GPU {stats[0]:.0f}C {stats[1]:.0f}MHz {stats[2]:.0f}W"
            print(f"step {step:5d}/{max_steps} | epoch {step / steps_per_epoch:.2f} | loss {loss_sum:.4f} | "
                  f"lr {lr:.2e} | norm {norm.item():.3f} | {dt * 1000:.0f} ms | {tokens / dt / 1e3:.1f}k tok/s | "
                  f"ETA {fmt_time(eta)}{gpu}")
            done = step + 1
            if done % args.ckpt_every == 0 or last or os.path.exists(stop_file):
                save_checkpoint(done)
            if os.path.exists(stop_file):
                print(f"stopping after step {step} as requested; checkpoint saved. Continue with --resume")
                stopped_early = True
                break
    except KeyboardInterrupt:
        save_checkpoint(step + 1 if completed else step)  # an unfinished step is simply redone
        print(f"\ninterrupted during step {step}; checkpoint saved. Continue with --resume")
        stopped_early = True

    if not stopped_early:
        model.eval()
        final_val = sft_val_loss(model, *val_sets["val"], args.micro_batch, device, dtype_ctx)
        atomic_save({"model": model.state_dict(), "config": mcfg.__dict__, "step": max_steps,
                     "val_loss": final_val, "sft": {"init": init_path, "name": meta["name"]}},
                    os.path.join(run_dir, "final.pt"))
        print(f"finished {max_steps} steps; final chat val loss {final_val:.4f}; saved {run_dir}/final.pt")
    if os.path.exists(stop_file):
        os.remove(stop_file)


if __name__ == "__main__":
    main()
