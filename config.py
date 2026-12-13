"""Model size presets (Phase 2) and training presets (Phase 3).

    PRESETS["medium"]          -> ModelConfig
    TRAIN_PRESETS["medium"]    -> TrainConfig (the overnight run)
    TRAIN_PRESETS["smoke"]     -> TrainConfig (~4 min sanity run on the small model)
"""
from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    vocab_size: int = 8192     # our BPE tokenizer (tokenizer/tokenizer.json)
    block_size: int = 512      # max context length in tokens
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 512          # d_model; head_dim = n_embd // n_head
    ffn_hidden: int = 1408     # SwiGLU hidden size (~8/3 * n_embd, rounded to a multiple of 128)
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # name: config                                                         parameters
    "small": ModelConfig(n_layer=8, n_head=6, n_embd=384, ffn_hidden=1024),     # ~17M
    "medium": ModelConfig(n_layer=12, n_head=8, n_embd=512, ffn_hidden=1408),   # ~43M  (recommended)
    "large": ModelConfig(n_layer=12, n_head=12, n_embd=768, ffn_hidden=2048),   # ~91M
}


@dataclass
class TrainConfig:
    model: str = "medium"              # key into PRESETS
    micro_batch: int = 16              # sequences per forward pass (16 x 512 fits in ~4.3 GB for medium)
    total_batch_tokens: int = 131072   # 2**17 tokens per optimizer step (gradient accumulation fills the gap)
    max_tokens: int | None = None      # None = one pass over all training shards (1,192M tokens)
    max_lr: float = 8e-4
    min_lr_ratio: float = 0.1          # cosine decay down to 10% of max_lr
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250              # steps between validation-loss + BLiMP evaluations
    eval_batches: int = 20             # micro-batches of the mixed val shard per evaluation
    source_eval_batches: int = 10      # micro-batches of each per-source val file
    blimp_per_test: int = 20           # BLiMP pairs per test during training (67 tests -> 1,340 pairs)
    sample_every: int = 500            # steps between printed text samples
    ckpt_every: int = 500              # steps between resumable checkpoints (~26 min for medium)
    keep_every: int = 2500             # also keep a weights-only snapshot every N steps (0 = never)
    seed: int = 1337


TRAIN_PRESETS = {
    "medium": TrainConfig(),
    "large": TrainConfig(model="large"),
    "small": TrainConfig(model="small", micro_batch=32),
    # ~152 steps on 20M tokens: checks that loss falls, evals, samples, checkpoints and resume all work
    "smoke": TrainConfig(model="small", micro_batch=32, max_tokens=20_000_000, warmup_steps=20,
                         eval_every=25, eval_batches=10, source_eval_batches=5, blimp_per_test=10,
                         sample_every=50, ckpt_every=50, keep_every=0),
}
