"""Pretraining data loader (Phase 3).

Walks the interleaved uint16 shards in order, so every token is seen exactly once per epoch.
Shards are memory-mapped and each batch is converted on the fly (uint16 -> int64), so RAM use stays
small. `state()` / `set_state()` let a checkpoint record and restore the exact reading position.
"""
import glob
import os

import numpy as np
import torch


class ShardLoader:
    def __init__(self, pattern: str, batch_size: int, seq_len: int):
        self.files = sorted(glob.glob(pattern))
        assert self.files, f"no shards match {pattern}"
        self.B, self.T = batch_size, seq_len
        self.set_state({"shard": 0, "pos": 0, "epoch": 0})

    def state(self) -> dict:
        return {"shard": self.shard, "pos": self.pos, "epoch": self.epoch}

    def set_state(self, state: dict):
        self.shard, self.pos, self.epoch = state["shard"], state["pos"], state.get("epoch", 0)
        self.tokens = np.load(self.files[self.shard], mmap_mode="r")

    def next_batch(self):
        B, T = self.B, self.T
        buf = torch.from_numpy(self.tokens[self.pos:self.pos + B * T + 1].astype(np.int64))
        x, y = buf[:-1].view(B, T), buf[1:].view(B, T)
        self.pos += B * T
        if self.pos + B * T + 1 > len(self.tokens):  # next batch would run off the end: next shard
            self.shard += 1
            if self.shard == len(self.files):
                self.shard, self.epoch = 0, self.epoch + 1
            self.set_state({"shard": self.shard, "pos": 0, "epoch": self.epoch})
        return x, y

    def describe(self) -> str:
        return f"{len(self.files)} shards ({os.path.basename(self.files[0])} ...)"
