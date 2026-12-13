"""Measure real training throughput (tokens/sec) and peak VRAM of model.py for each preset.

One step = bf16 autocast forward + backward + grad clip + fused AdamW, exactly as train.py will do.
Run from the project root:  python tools/bench_gpu.py [--tokens 1192000000]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from config import PRESETS  # noqa: E402
from model import GPT  # noqa: E402

# (preset, micro_batch): candidates that should fit in 8 GB
RUNS = [("small", 32), ("medium", 16), ("medium", 32), ("large", 16)]


def bench(preset, micro_batch, iters=20):
    cfg = PRESETS[preset]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GPT(cfg).cuda()
    opt = model.configure_optimizers(0.1, 1e-4, "cuda")
    x = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.block_size), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.block_size), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    tps = iters * micro_batch * cfg.block_size / (time.time() - t0)
    peak = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.max_memory_reserved() / 1e9
    del model, opt, x, y
    return model_params(cfg), tps, peak, reserved


def model_params(cfg):
    return GPT(cfg).num_params()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=1_192_000_000, help="training tokens for the time estimate")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"{torch.cuda.get_device_name(0)} ({total_gb:.1f} GB) | torch {torch.__version__}")
    for preset, mb in RUNS:
        try:
            n, tps, peak, reserved = bench(preset, mb)
            hours = args.tokens / tps / 3600
            print(f"{preset:7s} {n / 1e6:5.1f}M  micro-batch {mb:2d}x512  {tps / 1e3:5.1f}k tok/s  "
                  f"peak {peak:.2f} GB (reserved {reserved:.2f})  ->  {hours:4.1f} h for {args.tokens / 1e9:.2f}B tokens")
        except torch.OutOfMemoryError:
            print(f"{preset:7s} micro-batch {mb}: out of memory")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
