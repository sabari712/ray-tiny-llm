"""Llama-style decoder-only transformer (Phase 2).

Architecture: token embedding (tied with the output layer) -> n_layer x [RMSNorm -> attention with
RoPE -> residual, RMSNorm -> SwiGLU MLP -> residual] -> RMSNorm -> logits. No biases, no dropout.

The layout matches Hugging Face `LlamaForCausalLM` exactly (rotate-half RoPE, RMSNorm computed in
float32, SwiGLU = down(silu(gate(x)) * up(x))), so `export_hf.py` can convert the weights 1:1 and the
model runs in transformers / llama.cpp / Ollama. Q/K/V and gate/up are stored fused for speed and
split on export.

Training pieces follow the standard GPT-2 recipe: init with std 0.02 and residual projections
scaled by (2 * n_layer) ** -0.5, weight tying, AdamW with decay only on 2D tensors, fused AdamW.
"""
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# --------------------------------------------------------------------------- building blocks

class RMSNorm(nn.Module):
    """Same maths as transformers' LlamaRMSNorm: normalize in float32, cast back, then scale."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(head_dim: int, max_len: int, theta: float):
    """cos/sin tables of shape (max_len, head_dim), computed the way transformers does (float32)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.int64).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, n_head, T, head_dim); cos/sin: (T, head_dim)."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return x * cos + rotate_half(x) * sin


class KVCache:
    """Keys/values of past positions for fast generation. Buffers are allocated on first use so
    they match the dtype the model actually produces (bf16 under autocast, else float32)."""

    def __init__(self, cfg: ModelConfig, batch_size: int, max_len: int | None = None):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_len = max_len or cfg.block_size
        self.k = self.v = None
        self.pos = 0

    def reset(self):
        self.pos = 0

    def update(self, layer: int, k, v):
        """Store k, v (B, n_head, T, head_dim) at the current position; return all keys/values so far."""
        if self.k is None:
            shape = (self.cfg.n_layer, self.batch_size, self.cfg.n_head, self.max_len, self.cfg.head_dim)
            self.k = torch.zeros(shape, dtype=k.dtype, device=k.device)
            self.v = torch.zeros(shape, dtype=v.dtype, device=v.device)
        end = self.pos + k.size(2)
        assert end <= self.max_len, f"KV cache full ({end} > {self.max_len})"
        self.k[layer, :, :, self.pos:end] = k
        self.v[layer, :, :, self.pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)  # fused q, k, v (split on export)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj.SCALE_INIT = True

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is None:  # training / full forward: plain causal attention (flash kernel)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            k, v = cache.update(layer, k, v)
            past = k.size(2) - T
            if past == 0:      # prefill
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif T == 1:       # one new token attends to everything before it
                y = F.scaled_dot_product_attention(q, k, v)
            else:              # several new tokens on top of a filled cache
                mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.n_embd, 2 * cfg.ffn_hidden, bias=False)  # fused gate, up
        self.down = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)
        self.down.SCALE_INIT = True

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, layer)
        x = x + self.mlp(self.mlp_norm(x))
        return x


# --------------------------------------------------------------------------- the model

class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.tok_emb.weight = self.lm_head.weight  # weight tying
        cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "SCALE_INIT", False):
                std *= (2 * self.cfg.n_layer) ** -0.5  # keep the residual stream from growing with depth
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights are counted once

    def forward(self, idx, targets=None, cache: KVCache | None = None, last_only: bool = False):
        """idx: (B, T) token ids. targets: (B, T) with -1 for positions that should not be scored
        (used for SFT loss masking). Returns (logits, loss)."""
        B, T = idx.shape
        start = cache.pos if cache is not None else 0
        assert start + T <= self.cfg.block_size, f"sequence of {start + T} exceeds block_size {self.cfg.block_size}"
        cos, sin = self.rope_cos[start:start + T], self.rope_sin[start:start + T]

        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache, i)
        if cache is not None:
            cache.pos += T
        x = self.norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
            return logits, loss
        logits = self.lm_head(x[:, -1:, :] if last_only else x)
        return logits, None

    # ----------------------------------------------------------------------- training helper

    def configure_optimizers(self, weight_decay: float, learning_rate: float, device_type: str):
        """AdamW; weight decay only on 2D tensors (matmul weights, embeddings), never on norms."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        fused = device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=fused)

    # ----------------------------------------------------------------------- generation

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                 top_p: float | None = None, repetition_penalty: float = 1.0, stop_ids=None,
                 use_cache: bool = True, generator: torch.Generator | None = None):
        """Sample up to max_new_tokens after idx (B, T). temperature=0 means greedy.
        Stops early when every sequence has produced a token in stop_ids."""
        bs = self.cfg.block_size
        cache = KVCache(self.cfg, idx.size(0)) if use_cache else None
        out = idx
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            if cache is None:
                inp = out[:, -bs:]
            elif cache.pos == 0:
                inp = out[:, -bs:]                       # prefill with the (cropped) prompt
            elif cache.pos >= bs:
                cache.reset()                            # context full: re-prefill the most recent 3/4
                inp = out[:, -(bs * 3 // 4):]
            else:
                inp = out[:, -1:]                        # one new token per step
            logits, _ = self(inp, cache=cache, last_only=True)
            nxt = sample_next(logits[:, -1, :], out, temperature, top_k, top_p, repetition_penalty, generator)
            out = torch.cat((out, nxt), dim=1)
            if stop_ids is not None:
                finished |= torch.isin(nxt.squeeze(1), torch.as_tensor(list(stop_ids), device=out.device))
                if finished.all():
                    break
        return out

    @torch.no_grad()
    def stream(self, ids: list[int], max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
               top_p: float | None = None, repetition_penalty: float = 1.0, stop_ids=(),
               generator: torch.Generator | None = None):
        """Like generate() for one sequence, but yields each new token id as soon as it is sampled
        (for chat.py and generate.py). A stop token is yielded too, then the stream ends."""
        device = next(self.parameters()).device
        bs = self.cfg.block_size
        cache = KVCache(self.cfg, 1)
        out = torch.tensor([ids], device=device)
        inp = out[:, -bs:]
        for _ in range(max_new_tokens):
            if cache.pos >= bs:                          # context full: re-prefill the most recent 3/4
                cache.reset()
                inp = out[:, -(bs * 3 // 4):]
            logits, _ = self(inp, cache=cache, last_only=True)
            nxt = sample_next(logits[:, -1, :], out, temperature, top_k, top_p, repetition_penalty, generator)
            out = torch.cat((out, nxt), dim=1)
            inp = nxt
            token = nxt.item()
            yield token
            if token in stop_ids:
                return


def sample_next(logits, previous, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0,
                generator=None):
    """Pick the next token from logits (B, V). previous (B, T) is used for the repetition penalty."""
    logits = logits.float()
    if repetition_penalty != 1.0:  # same rule as transformers: shrink scores of tokens already seen
        seen = torch.gather(logits, 1, previous)
        seen = torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty)
        logits = logits.scatter(1, previous, seen)
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p          # always keeps the most likely token
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator)


if __name__ == "__main__":
    from config import PRESETS
    for name, c in PRESETS.items():
        print(f"{name:7s} {GPT(c).num_params() / 1e6:6.1f}M parameters")
