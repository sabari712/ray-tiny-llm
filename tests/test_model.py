"""Phase 2 tests for model.py. Run from the project root:

    python tests/test_model.py          # prints PASS / FAIL per test (~1-2 min on the GPU)
    python -m pytest tests -q           # same tests, if pytest is installed

1. parameter counts match the formula and the PLAN.md table
2. forward/backward: shapes, finite gradients, loss ~ ln(vocab) at init, -1 targets ignored, length limit
3. overfit one fixed batch of text (this repo's model.py source): loss < 0.1
4. reference match: same weights in Hugging Face LlamaForCausalLM give the same logits
5. KV cache: cached logits == full forward, greedy generation identical with/without cache
"""
import functools
import math
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from config import PRESETS  # noqa: E402
from model import GPT, KVCache, RMSNorm  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OVERFIT_TEXT = os.path.join(ROOT, "model.py")
TOKENIZER = os.path.join(ROOT, "tokenizer", "tokenizer.json")
EXPECTED_MILLIONS = {"small": 17.3, "medium": 42.7, "large": 91.2}  # PLAN.md / benchmark table


def expected_params(c):
    per_layer = 4 * c.n_embd ** 2 + 3 * c.n_embd * c.ffn_hidden + 2 * c.n_embd  # attn + SwiGLU + 2 norms
    return c.vocab_size * c.n_embd + c.n_layer * per_layer + c.n_embd           # tied embedding + final norm


@functools.lru_cache(maxsize=1)
def overfit_model():
    """Train the medium model on one fixed batch (8 x 128 tokens) for 300 steps. Shared by tests 3-5."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    ids = tok.encode(open(OVERFIT_TEXT, encoding="utf-8").read()[:20000]).ids
    B, T = 8, 128
    buf = torch.tensor(ids[:B * T + 1])
    x, y = buf[:-1].view(B, T).to(DEVICE), buf[1:].view(B, T).to(DEVICE)

    torch.manual_seed(1337)
    model = GPT(PRESETS["medium"]).to(DEVICE)
    opt = model.configure_optimizers(weight_decay=0.0, learning_rate=1e-3, device_type=DEVICE)
    losses = []
    for _ in range(300):
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    model.eval()
    return model, x, losses, tok


# --------------------------------------------------------------------------- tests

def test_1_param_counts():
    for name, cfg in PRESETS.items():
        n = GPT(cfg).num_params()
        assert n == expected_params(cfg), f"{name}: {n:,} != {expected_params(cfg):,}"
        assert round(n / 1e6, 1) == EXPECTED_MILLIONS[name], f"{name}: {n / 1e6:.1f}M"
        print(f"    {name:7s} {n:>11,} parameters")


def test_2_forward_backward():
    torch.manual_seed(0)
    cfg = PRESETS["medium"]
    V, B, T = cfg.vocab_size, 4, cfg.block_size
    model = GPT(cfg).to(DEVICE)
    x = torch.randint(0, V, (B, T), device=DEVICE)
    y = torch.randint(0, V, (B, T), device=DEVICE)

    logits, loss = model(x, y)
    assert logits.shape == (B, T, V), logits.shape
    # a fresh model should be maximally unsure: loss ~ -ln(1/V) = ln(8192) = 9.01
    assert abs(loss.item() - math.log(V)) < 0.3, f"init loss {loss.item():.3f} vs ln(V) {math.log(V):.3f}"
    print(f"    init loss {loss.item():.3f}  (ln {V} = {math.log(V):.3f})")

    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, f"bad gradients: {missing[:5]}"

    y_masked = y.clone()
    y_masked[:, : T // 2] = -1  # SFT-style: unscored positions
    _, loss_masked = model(x, y_masked)
    assert torch.isfinite(loss_masked), "loss with -1 targets is not finite"
    with torch.no_grad():  # -1 positions must not count: same loss as scoring only the second half
        logits_full, _ = model(x)
        expected = torch.nn.functional.cross_entropy(
            logits_full[:, T // 2:].float().reshape(-1, V), y[:, T // 2:].reshape(-1))
    assert abs(loss_masked.item() - expected.item()) < 1e-4, "-1 targets are not ignored"

    with torch.no_grad():
        logits, loss = model(x)
        assert loss is None and logits.shape == (B, T, V)
        logits, _ = model(x, last_only=True)
        assert logits.shape == (B, 1, V)
        if DEVICE == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, l_bf16 = model(x, y)
            assert abs(l_bf16.item() - math.log(V)) < 0.3, "bf16 autocast forward disagrees"

    rejected = False
    try:
        model(torch.zeros(1, T + 1, dtype=torch.long, device=DEVICE))
    except AssertionError as e:
        rejected = "exceeds block_size" in str(e)
    assert rejected, "input longer than block_size was not rejected"
    print(f"    logits {(B, T, V)}, all {sum(1 for _ in model.parameters())} parameter tensors got finite gradients, "
          f"-1 targets ignored, over-long input rejected")


def test_3_overfit_one_batch():
    _, _, losses, _ = overfit_model()
    print("    loss: " + "  ".join(f"step {i}: {losses[i]:.3f}" for i in (0, 50, 100, 150, 200, 299)))
    assert losses[0] > 8.5, f"initial loss {losses[0]:.3f} should be ~9"
    assert min(losses[-10:]) < 0.1, f"did not memorise the batch: final loss {losses[-1]:.3f}"


def test_4_matches_hf_llama():
    from export_hf import build_hf_model

    def compare(model, x, label):
        hf = build_hf_model(model.state_dict(), model.cfg).to(DEVICE).eval()
        with torch.no_grad():
            ours, _ = model(x)
            theirs = hf(x).logits.float()
        diff = (ours - theirs).abs().max().item()
        scale = theirs.abs().max().item()
        agree = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
        print(f"    {label}: max |logit diff| {diff:.2e} (logits up to {scale:.1f}), argmax agreement {agree:.2%}")
        assert diff < 1e-3 * max(1.0, scale), f"{label}: logits differ by {diff}"
        assert agree == 1.0, f"{label}: predictions differ"

    # trained medium model (confident predictions make any mismatch visible)
    model, x, _, _ = overfit_model()
    compare(model, x, "medium, overfit weights")

    # random small model with non-trivial norm weights (different head count: 6 heads of 64)
    torch.manual_seed(0)
    small = GPT(PRESETS["small"])
    with torch.no_grad():
        for m in small.modules():
            if isinstance(m, RMSNorm):
                m.weight.add_(0.2 * torch.randn_like(m.weight))
    small = small.to(DEVICE).eval()
    compare(small, torch.randint(0, small.cfg.vocab_size, (2, 300), device=DEVICE), "small, random weights")


def test_5_kv_cache():
    model, x, _, tok = overfit_model()
    seq = x[:1, :96]
    with torch.no_grad():
        full, _ = model(seq)
        cache = KVCache(model.cfg, 1)
        parts = [model(seq[:, :40], cache=cache)[0]]          # prefill 40 tokens
        parts.append(model(seq[:, 40:50], cache=cache)[0])    # 10 tokens on top of a filled cache
        parts += [model(seq[:, t:t + 1], cache=cache)[0] for t in range(50, 96)]  # then one at a time
        incremental = torch.cat(parts, dim=1)
    diff = (incremental - full).abs().max().item()
    scale = full.abs().max().item()
    print(f"    cached vs full forward: max |logit diff| {diff:.2e} (logits up to {scale:.1f})")
    assert diff < 1e-3 * max(1.0, scale), f"cached logits differ by {diff}"

    prompt = x[:1, :32]
    with_cache = model.generate(prompt, 64, temperature=0, use_cache=True)
    without = model.generate(prompt, 64, temperature=0, use_cache=False)
    assert torch.equal(with_cache, without), "greedy generation differs with/without KV cache"

    recalled = (with_cache[0, 32:96] == x[0, 32:96]).float().mean().item()
    print(f"    greedy continuation reproduces {recalled:.0%} of the memorised text:")
    print("    | " + tok.decode(with_cache[0, 32:96].tolist()).replace("\n", "\n    | "))
    assert recalled > 0.9, f"overfit model only recalled {recalled:.0%}"

    # generating past block_size exercises the cache re-prefill path
    long = model.generate(prompt, model.cfg.block_size + 20, temperature=1.0, top_k=50, top_p=0.9,
                          repetition_penalty=1.1)
    assert long.shape == (1, 32 + model.cfg.block_size + 20), long.shape


# --------------------------------------------------------------------------- runner

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}), torch {torch.__version__}")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        print(f"\n{name}")
        t0 = time.time()
        try:
            fn()
            print(f"  PASS  ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print(f"  FAIL  ({time.time() - t0:.1f}s)")
            failed.append(name)
    print(f"\n{len(tests) - len(failed)}/{len(tests)} tests passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
