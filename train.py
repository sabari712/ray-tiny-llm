"""Phase 3: pretraining (Phase 4 will add chat fine-tuning to this file).

The core loop is the standard GPT-2 recipe: fixed token batch with gradient accumulation,
loss / grad_accum, clip 1.0, warmup + cosine LR, bf16 autocast, fused AdamW, tok/s timing.
Added for a laptop: resumable checkpoints (model, optimizer, data position, RNG), graceful stop,
per-source validation, BLiMP grammar score, GPU temperature/clock logging, NaN guard.

Usage (from the project root):
    python train.py --preset smoke                  # ~4 min sanity run, small model, 20M tokens
    python train.py --preset medium                 # the real run: 43M model, 1,192M tokens, ~8 h
    python train.py --preset medium --resume        # continue after a stop, crash or reboot

Stop safely at any time: press Ctrl+C, or create an empty file named STOP in the run folder
(runs/<name>/STOP). The current step finishes, a checkpoint is written, and --resume continues.

Outputs in runs/<name>/:
    log.txt       "step stream value" lines (train, val, val_<source>, blimp, lr, norm, tok_s, gpu_temp, ...)
    samples.txt   text samples during training
    latest.pt     resumable checkpoint (overwritten atomically)
    step_NNNNN.pt weights-only snapshots;  final.pt  weights-only final model (input to Phase 4 / export)
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import torch
from tokenizers import Tokenizer

from config import PRESETS, TRAIN_PRESETS, TrainConfig
from dataloader import ShardLoader
from evaluation import blimp_accuracy, load_blimp, sample_texts, val_loss
from model import GPT

DATA = "tokenized"
SAMPLE_PROMPTS = ["Once upon a time", "The sun is", "Hello! My name is", "Dogs are animals that"]


# --------------------------------------------------------------------------- helpers

def get_lr(step: int, tc: TrainConfig, max_steps: int) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    min_lr = tc.max_lr * tc.min_lr_ratio
    if step < tc.warmup_steps:
        return tc.max_lr * (step + 1) / tc.warmup_steps
    if step >= max_steps:
        return min_lr
    ratio = (step - tc.warmup_steps) / max(1, max_steps - tc.warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (tc.max_lr - min_lr)


def gpu_stats():
    """(temperature C, SM clock MHz, power W) from nvidia-smi, or None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return tuple(float(v) for v in out.strip().splitlines()[0].split(","))
    except Exception:  # noqa: BLE001
        return None


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # never leaves a half-written checkpoint behind


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())  # RNG states must be CPU ByteTensors
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


class Tee:
    """Send everything printed (including error tracebacks) to the console and to runs/<name>/console.txt."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):  # anything else (encoding, isatty, ...) comes from the real stream
        return getattr(self.stream, name)


class Log:
    def __init__(self, path, fresh):
        self.f = open(path, "w" if fresh else "a", encoding="utf-8")

    def __call__(self, step, stream, value):
        self.f.write(f"{step} {stream} {value:.6g}\n")
        self.f.flush()


def fmt_time(seconds):
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h}h{m:02d}m"


# --------------------------------------------------------------------------- main

def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="medium", choices=list(TRAIN_PRESETS))
    ap.add_argument("--name", help="run folder name under runs/ (default: the preset name)")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/latest.pt")
    ap.add_argument("--overwrite", action="store_true", help="start fresh even if the run folder has a checkpoint")
    ap.add_argument("--stop-at", type=int, help="save and exit after this many steps (used to test resume)")
    ap.add_argument("--max-lr", type=float)
    ap.add_argument("--max-tokens", type=int)
    args = ap.parse_args()

    tc = TRAIN_PRESETS[args.preset]
    if args.max_lr is not None:
        tc = replace(tc, max_lr=args.max_lr)
    if args.max_tokens is not None:
        tc = replace(tc, max_tokens=args.max_tokens)
    mcfg = PRESETS[tc.model]
    run_dir = os.path.join("runs", args.name or args.preset)
    os.makedirs(run_dir, exist_ok=True)
    console_path = os.path.join(run_dir, "console.txt")
    sys.stdout = Tee(sys.stdout, console_path)
    sys.stderr = Tee(sys.stderr, console_path)
    print(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')}  python {' '.join(sys.argv)} =====")
    latest, stop_file = os.path.join(run_dir, "latest.pt"), os.path.join(run_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    assert torch.cuda.is_available(), "training needs the GPU"
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(tc.seed)
    random.seed(tc.seed)
    np.random.seed(tc.seed)

    # ---- batch geometry and length of the run
    micro_tokens = tc.micro_batch * mcfg.block_size
    assert tc.total_batch_tokens % micro_tokens == 0, "total_batch_tokens must be a multiple of micro_batch*block_size"
    grad_accum = tc.total_batch_tokens // micro_tokens
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    available = sum(s["tokens"] for s in meta["train_shards"])
    max_steps = (tc.max_tokens or available) // tc.total_batch_tokens

    # ---- model, optimizer, data, evaluation data
    model = GPT(mcfg).to(device)
    optimizer = model.configure_optimizers(tc.weight_decay, tc.max_lr, device)
    loader = ShardLoader(os.path.join(DATA, "pretrain_train_*.npy"), tc.micro_batch, mcfg.block_size)
    val_sets = {"val": (np.load(os.path.join(DATA, "pretrain_val_000000.npy"), mmap_mode="r"), tc.eval_batches)}
    for source in meta["encode"]:
        val_sets[f"val_{source}"] = (np.load(os.path.join(DATA, f"val_{source}.npy"), mmap_mode="r"),
                                     tc.source_eval_batches)
    tokenizer = Tokenizer.from_file(meta["tokenizer"])
    blimp_pairs = load_blimp(per_test=tc.blimp_per_test)

    start_step, best_val = 0, float("inf")
    if args.resume:
        assert os.path.exists(latest), f"nothing to resume: {latest} not found"
        ck = torch.load(latest, map_location="cpu", weights_only=False)  # load_state_dict copies to the GPU
        if ck["model_config"] != asdict(mcfg) or ck["train_config"] != asdict(tc):
            raise SystemExit("checkpoint was made with different settings; resume with the same --preset/options")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        loader.set_state(ck["loader"])
        set_rng_state(ck["rng"])
        start_step, best_val = ck["step"], ck.get("best_val", best_val)
        print(f"resumed from {latest} at step {start_step} (data: shard {loader.shard + 1}, pos {loader.pos:,})")
    elif os.path.exists(latest) and not args.overwrite:
        raise SystemExit(f"{latest} exists. Use --resume to continue it or --overwrite to start over.")
    log = Log(os.path.join(run_dir, "log.txt"), fresh=not args.resume)
    samples_f = open(os.path.join(run_dir, "samples.txt"), "a" if args.resume else "w", encoding="utf-8")
    json.dump({"model": asdict(mcfg), "train": asdict(tc), "max_steps": max_steps, "grad_accum": grad_accum},
              open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    print(f"model {tc.model}: {model.num_params() / 1e6:.1f}M params | {max_steps:,} steps x "
          f"{tc.total_batch_tokens:,} tokens = {max_steps * tc.total_batch_tokens / 1e6:,.0f}M tokens | "
          f"micro-batch {tc.micro_batch} x {mcfg.block_size}, grad accum {grad_accum} | data: {loader.describe()}")

    def save_checkpoint(next_step, loader_state):
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "loader": loader_state,
                     "rng": rng_state(), "step": next_step, "best_val": best_val,
                     "model_config": asdict(mcfg), "train_config": asdict(tc)}, latest)

    def save_weights(path, step, extra=None):
        atomic_save({"model": model.state_dict(), "config": asdict(mcfg), "step": step, **(extra or {})}, path)

    def evaluate(step):
        nonlocal best_val
        model.eval()
        t0 = time.time()
        results = {name: val_loss(model, toks, tc.micro_batch, nb, device) for name, (toks, nb) in val_sets.items()}
        acc, per_field = blimp_accuracy(model, tokenizer, blimp_pairs, device)
        model.train()
        for name, v in results.items():
            log(step, name, v)
        log(step, "blimp", acc)
        best_val = min(best_val, results["val"])
        per_src = "  ".join(f"{k[4:]} {v:.3f}" for k, v in results.items() if k != "val")
        print(f"  eval @ step {step}: val loss {results['val']:.4f} ({per_src}) | BLiMP {acc:.1%} "
              f"({len(blimp_pairs):,} pairs) | {time.time() - t0:.1f}s")
        return results["val"]

    def write_samples(step):
        model.eval()
        texts = sample_texts(model, tokenizer, SAMPLE_PROMPTS, device)
        model.train()
        samples_f.write(f"===== step {step} =====\n" + "\n---\n".join(texts) + "\n\n")
        samples_f.flush()
        print(f"  samples @ step {step}:")
        for t in texts:
            print("    > " + t.replace("\n", " / ")[:200])

    # ---- training loop
    step_times, step = [], start_step
    stopped_early, completed = False, False
    loader_state_at_start = loader.state()
    try:
        for step in range(start_step, max_steps):
            last = step == max_steps - 1
            loader_state_at_start, completed = loader.state(), False  # eval/samples don't touch the loader
            if step % tc.eval_every == 0 or last:
                evaluate(step)
            if (step > 0 and step % tc.sample_every == 0) or last:
                write_samples(step)

            t0 = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_accum = torch.zeros((), device=device)
            for _ in range(grad_accum):
                x, y = loader.next_batch()
                x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
                with torch.autocast(device, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss = loss / grad_accum  # gradients add up across micro-steps, so average the loss
                loss_accum += loss.detach()
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            lr = get_lr(step, tc, max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            train_loss = loss_accum.item()
            if not math.isfinite(train_loss):
                raise SystemExit(f"loss became {train_loss} at step {step}; stopping without overwriting checkpoints")
            optimizer.step()
            completed = True
            torch.cuda.synchronize()
            dt = time.time() - t0

            step_times = (step_times + [dt])[-20:]
            tok_s = tc.total_batch_tokens / dt
            eta = sum(step_times) / len(step_times) * (max_steps - step - 1)
            log(step, "train", train_loss)
            log(step, "lr", lr)
            log(step, "norm", norm.item())
            log(step, "tok_s", tok_s)
            gpu = ""
            if step % 10 == 0:
                stats = gpu_stats()
                if stats:
                    log(step, "gpu_temp", stats[0])
                    log(step, "gpu_clock", stats[1])
                    log(step, "gpu_power", stats[2])
                    gpu = f" | GPU {stats[0]:.0f}C {stats[1]:.0f}MHz {stats[2]:.0f}W"
            print(f"step {step:5d}/{max_steps} | loss {train_loss:.4f} | lr {lr:.2e} | norm {norm.item():.3f} | "
                  f"{dt * 1000:.0f} ms | {tok_s / 1e3:.1f}k tok/s | ETA {fmt_time(eta)}{gpu}")

            done = step + 1
            if done % tc.ckpt_every == 0 or last or done == args.stop_at or os.path.exists(stop_file):
                save_checkpoint(done, loader.state())
            if tc.keep_every and done % tc.keep_every == 0:
                save_weights(os.path.join(run_dir, f"step_{done:05d}.pt"), done)
            if done == args.stop_at or os.path.exists(stop_file):
                print(f"stopping after step {step} as requested; checkpoint saved. Continue with --resume")
                stopped_early = True
                break
    except KeyboardInterrupt:
        if completed:   # the weight update for this step already happened: continue with the next one
            save_checkpoint(step + 1, loader.state())
        else:           # weights unchanged since the step began: redo this step from its first batch
            save_checkpoint(step, loader_state_at_start)
        print(f"\ninterrupted during step {step}; checkpoint saved. Continue with --resume")
        stopped_early = True

    if not stopped_early:
        final_val = val_loss(model.eval(), val_sets["val"][0], tc.micro_batch, tc.eval_batches, device)
        save_weights(os.path.join(run_dir, "final.pt"), max_steps, {"val_loss": final_val})
        print(f"finished {max_steps} steps; final val loss {final_val:.4f}; saved {run_dir}/final.pt")
    if os.path.exists(stop_file):
        os.remove(stop_file)


if __name__ == "__main__":
    main()
