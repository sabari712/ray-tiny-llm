"""Phase 6 (optional): export a checkpoint to a GGUF file for Ollama / llama.cpp, plus an Ollama Modelfile.

Usage (from the project root):
    python export_gguf.py                                    # Ray v4 -> exports/ray-v4-f16.gguf + exports/Modelfile
    python export_gguf.py --checkpoint runs/medium/final.pt --out exports/ray-base-f16.gguf --no-modelfile
    ollama create ray -f exports/Modelfile                   # then: ollama run ray

The GGUF is written directly (format v3, no extra packages). It uses llama.cpp's "llama" architecture:
our weights map 1:1 onto Llama (see export_hf.py), with two details:
  - q and k weights are permuted from the Hugging Face rotate-half RoPE layout to the interleaved layout
    llama.cpp uses (the same permutation as llama.cpp's convert_hf_to_gguf.py);
  - the tokenizer is byte-level BPE with digits split one by one, then the GPT-2 split rule. That is the
    same pre-tokenizer as SmolLM, so tokenizer.ggml.pre = "smollm".
Matrices are stored as F16, norm weights as F32 (85 MB in total).
"""
import argparse
import json
import os
import struct

import numpy as np
import torch

from config import ModelConfig
from export_hf import to_hf_state_dict

# GGUF value types and GGML tensor types (from ggml/gguf.h)
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
GGML_F32, GGML_F16 = 0, 1
ALIGN = 32
TOKEN_NORMAL, TOKEN_CONTROL = 1, 3

CHAT_TEMPLATE = (  # Jinja, for llama.cpp; <|endoftext|> comes from add_bos_token
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|system|>{{ message['content'] }}<|end|>"
    "{% elif message['role'] == 'user' %}<|user|>{{ message['content'] }}<|end|>"
    "{% elif message['role'] == 'assistant' %}<|assistant|>{{ message['content'] }}<|end|>"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
# Same split as our tokenizer (Digits(individual) then GPT-2 regex) as one regex, for runtimes that read it
PRETOKENIZER_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

MODELFILE = '''# Ray v4: a 43M-parameter chat model trained from scratch on a laptop (see README.md).
FROM ./{gguf}

# Ray's chat format: <|endoftext|><|system|>S<|end|><|user|>U<|end|><|assistant|>A<|end|>...
# (<|endoftext|> is added automatically as the BOS token)
TEMPLATE """{{{{- range .Messages }}}}
{{{{- if eq .Role "system" }}}}<|system|>{{{{ .Content }}}}<|end|>
{{{{- else if eq .Role "user" }}}}<|user|>{{{{ .Content }}}}<|end|>
{{{{- else if eq .Role "assistant" }}}}<|assistant|>{{{{ .Content }}}}<|end|>
{{{{- end }}}}
{{{{- end }}}}<|assistant|>"""
SYSTEM """You are a friendly assistant."""

# Same sampling as chat.py and the Phase 5 test
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 512
PARAMETER num_predict 200
PARAMETER stop "<|end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER stop "<|user|>"
'''


class GGUFWriter:
    def __init__(self):
        self.kv = []       # encoded key/value pairs
        self.tensors = []  # (name, numpy array, ggml type)

    @staticmethod
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _value(self, vtype, value) -> bytes:
        if vtype == STRING:
            return self._str(value)
        fmt = {UINT32: "<I", INT32: "<i", FLOAT32: "<f", BOOL: "<?"}[vtype]
        return struct.pack(fmt, value)

    def add(self, key, vtype, value):
        self.kv.append(self._str(key) + struct.pack("<I", vtype) + self._value(vtype, value))

    def add_array(self, key, etype, values):
        body = b"".join(self._value(etype, v) for v in values)
        self.kv.append(self._str(key) + struct.pack("<I", ARRAY) + struct.pack("<IQ", etype, len(values)) + body)

    def add_tensor(self, name, array: np.ndarray):
        array = np.ascontiguousarray(array)
        gtype = GGML_F32 if array.dtype == np.float32 else GGML_F16
        self.tensors.append((name, array, gtype))

    def write(self, path):
        def pad(n):
            return (ALIGN - n % ALIGN) % ALIGN
        infos, offset = [], 0
        for name, arr, gtype in self.tensors:
            dims = list(reversed(arr.shape))  # GGML lists the fastest-moving dimension first
            infos.append(self._str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
                         + struct.pack("<IQ", gtype, offset))
            offset += arr.nbytes + pad(arr.nbytes)
        header = struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.kv))  # "GGUF", version 3
        meta = header + b"".join(self.kv) + b"".join(infos)
        with open(path, "wb") as f:
            f.write(meta + b"\0" * pad(len(meta)))
            for _, arr, _ in self.tensors:
                f.write(arr.tobytes())
                f.write(b"\0" * pad(arr.nbytes))


def permute_for_rope(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """Hugging Face rotate-half layout -> llama.cpp interleaved layout (as in convert_hf_to_gguf.py)."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def build(checkpoint, tokenizer_path, name):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    hf = {k: v.float() for k, v in to_hf_state_dict(ck["model"], cfg).items()}
    tok = json.load(open(tokenizer_path, encoding="utf-8"))
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(cfg.vocab_size)), "vocab ids must be 0..vocab_size-1"
    special = {a["id"] for a in tok["added_tokens"] if a["special"]}
    ids = {a["content"]: a["id"] for a in tok["added_tokens"]}

    w = GGUFWriter()
    w.add("general.architecture", STRING, "llama")
    w.add("general.name", STRING, name)
    w.add("general.file_type", UINT32, 1)  # mostly F16
    w.add("llama.context_length", UINT32, cfg.block_size)
    w.add("llama.embedding_length", UINT32, cfg.n_embd)
    w.add("llama.block_count", UINT32, cfg.n_layer)
    w.add("llama.feed_forward_length", UINT32, cfg.ffn_hidden)
    w.add("llama.attention.head_count", UINT32, cfg.n_head)
    w.add("llama.attention.head_count_kv", UINT32, cfg.n_head)
    w.add("llama.attention.layer_norm_rms_epsilon", FLOAT32, cfg.norm_eps)
    w.add("llama.rope.freq_base", FLOAT32, cfg.rope_theta)
    w.add("llama.rope.dimension_count", UINT32, cfg.head_dim)
    w.add("llama.vocab_size", UINT32, cfg.vocab_size)
    w.add("tokenizer.ggml.model", STRING, "gpt2")
    w.add("tokenizer.ggml.pre", STRING, "smollm")
    w.add("tokenizer.ggml.pretokenizer", STRING, PRETOKENIZER_REGEX)
    w.add_array("tokenizer.ggml.tokens", STRING, [t for t, _ in vocab])
    w.add_array("tokenizer.ggml.token_type", INT32, [TOKEN_CONTROL if i in special else TOKEN_NORMAL for _, i in vocab])
    w.add_array("tokenizer.ggml.merges", STRING, [" ".join(m) if isinstance(m, list) else m for m in tok["model"]["merges"]])
    w.add("tokenizer.ggml.bos_token_id", UINT32, ids["<|endoftext|>"])
    w.add("tokenizer.ggml.eos_token_id", UINT32, ids["<|end|>"])
    w.add_array("tokenizer.ggml.eos_token_ids", INT32, [ids["<|end|>"], ids["<|endoftext|>"]])
    w.add("tokenizer.ggml.eot_token_id", UINT32, ids["<|end|>"])
    w.add("tokenizer.ggml.padding_token_id", UINT32, ids["<|pad|>"])
    w.add("tokenizer.ggml.add_bos_token", BOOL, True)
    w.add("tokenizer.ggml.add_eos_token", BOOL, False)
    w.add("tokenizer.chat_template", STRING, CHAT_TEMPLATE)

    f16 = lambda t: t.numpy().astype(np.float16)  # noqa: E731
    f32 = lambda t: t.numpy().astype(np.float32)  # noqa: E731
    w.add_tensor("token_embd.weight", f16(hf["model.embed_tokens.weight"]))
    for i in range(cfg.n_layer):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        w.add_tensor(b + "attn_norm.weight", f32(hf[p + "input_layernorm.weight"]))
        w.add_tensor(b + "attn_q.weight", f16(permute_for_rope(hf[p + "self_attn.q_proj.weight"], cfg.n_head)))
        w.add_tensor(b + "attn_k.weight", f16(permute_for_rope(hf[p + "self_attn.k_proj.weight"], cfg.n_head)))
        w.add_tensor(b + "attn_v.weight", f16(hf[p + "self_attn.v_proj.weight"]))
        w.add_tensor(b + "attn_output.weight", f16(hf[p + "self_attn.o_proj.weight"]))
        w.add_tensor(b + "ffn_norm.weight", f32(hf[p + "post_attention_layernorm.weight"]))
        w.add_tensor(b + "ffn_gate.weight", f16(hf[p + "mlp.gate_proj.weight"]))
        w.add_tensor(b + "ffn_up.weight", f16(hf[p + "mlp.up_proj.weight"]))
        w.add_tensor(b + "ffn_down.weight", f16(hf[p + "mlp.down_proj.weight"]))
    w.add_tensor("output_norm.weight", f32(hf["model.norm.weight"]))
    w.add_tensor("output.weight", f16(hf["lm_head.weight"]))  # tied to token_embd; stored for compatibility
    return w, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join("runs", "sft_v4", "final.pt"))
    ap.add_argument("--tokenizer", default=os.path.join("tokenizer", "tokenizer.json"))
    ap.add_argument("--out", default=os.path.join("exports", "ray-v4-f16.gguf"))
    ap.add_argument("--name", default="Ray v4")
    ap.add_argument("--no-modelfile", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    w, cfg = build(args.checkpoint, args.tokenizer, args.name)
    w.write(args.out)
    n = sum(a.size for _, a, _ in w.tensors)
    print(f"wrote {args.out}: {len(w.tensors)} tensors, {n / 1e6:.1f}M values, {len(w.kv)} metadata keys, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")
    if not args.no_modelfile:
        path = os.path.join(os.path.dirname(args.out) or ".", "Modelfile")
        open(path, "w", encoding="utf-8").write(MODELFILE.format(gguf=os.path.basename(args.out)))
        print(f"wrote {path}  ->  ollama create ray -f {path}")


if __name__ == "__main__":
    main()
