"""Convert our model to Hugging Face `LlamaForCausalLM` (used by the Phase 2 reference-match test
and the optional Phase 6 export to transformers / llama.cpp / Ollama).

Usage:
    python export_hf.py --checkpoint checkpoints/pretrain_final.pt --out exports/hf

Our weights map 1:1 onto Llama; only the fused tensors are split:
    blocks.i.attn.qkv      -> self_attn.{q,k,v}_proj     (rows [0:d], [d:2d], [2d:3d])
    blocks.i.mlp.gate_up   -> mlp.{gate,up}_proj         (rows [0:ffn], [ffn:2ffn])
"""
import argparse
import os
import sys

import torch

from config import ModelConfig


def import_transformers():
    """transformers 5.0.0 crashes on import with the installed `kernels` 0.15.2 package (it builds a
    LayerRepository without a version). It falls back cleanly when `kernels` is missing, so hide it
    from this process only. We don't use hub kernels anyway."""
    sys.modules.setdefault("kernels", None)
    import transformers
    return transformers


def hf_config(cfg: ModelConfig):
    tf = import_transformers()
    return tf.LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.n_embd,
        intermediate_size=cfg.ffn_hidden,
        num_hidden_layers=cfg.n_layer,
        num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.n_head,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.block_size,
        rms_norm_eps=cfg.norm_eps,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        bos_token_id=None,
        eos_token_id=0,   # <|endoftext|>
        pad_token_id=1,   # <|pad|>
    )


def to_hf_state_dict(sd: dict, cfg: ModelConfig) -> dict:
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}  # strip torch.compile prefix
    d, ffn = cfg.n_embd, cfg.ffn_hidden
    out = {"model.embed_tokens.weight": sd["tok_emb.weight"],
           "lm_head.weight": sd["lm_head.weight"],
           "model.norm.weight": sd["norm.weight"]}
    for i in range(cfg.n_layer):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        qkv = sd[p + "attn.qkv.weight"]
        gate_up = sd[p + "mlp.gate_up.weight"]
        out.update({
            q + "self_attn.q_proj.weight": qkv[:d],
            q + "self_attn.k_proj.weight": qkv[d:2 * d],
            q + "self_attn.v_proj.weight": qkv[2 * d:],
            q + "self_attn.o_proj.weight": sd[p + "attn.proj.weight"],
            q + "mlp.gate_proj.weight": gate_up[:ffn],
            q + "mlp.up_proj.weight": gate_up[ffn:],
            q + "mlp.down_proj.weight": sd[p + "mlp.down.weight"],
            q + "input_layernorm.weight": sd[p + "attn_norm.weight"],
            q + "post_attention_layernorm.weight": sd[p + "mlp_norm.weight"],
        })
    return {k: v.detach().clone().contiguous() for k, v in out.items()}


def build_hf_model(sd: dict, cfg: ModelConfig):
    tf = import_transformers()
    hf = tf.LlamaForCausalLM(hf_config(cfg))
    result = hf.load_state_dict(to_hf_state_dict(sd, cfg), strict=True)
    assert not result.missing_keys and not result.unexpected_keys, result
    return hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="our checkpoint: {'model': state_dict, 'config': dict}")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="exports/hf")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    hf = build_hf_model(ckpt["model"], cfg)
    os.makedirs(args.out, exist_ok=True)
    hf.save_pretrained(args.out)

    tf = import_transformers()
    tok = tf.PreTrainedTokenizerFast(tokenizer_file=args.tokenizer, eos_token="<|endoftext|>", pad_token="<|pad|>")
    tok.save_pretrained(args.out)
    print(f"saved Hugging Face Llama model + tokenizer to {args.out}")


if __name__ == "__main__":
    main()
