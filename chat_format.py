"""The chat format shared by SFT (data/prepare_sft.py, sft.py) and inference (chat.py, evaluation).

    <|endoftext|>[<|system|>S<|end|>]<|user|>U<|end|><|assistant|>A<|end|><|user|>...<|assistant|>
The model writes the assistant reply and ends it with <|end|>.
"""
import torch

from data.common import clean

EOT, PAD, USER, ASSISTANT, SYSTEM, END = range(6)
ROLE_ID = {"user": USER, "assistant": ASSISTANT, "system": SYSTEM}
DEFAULT_SYSTEM = "You are a friendly assistant."


def encode_chat(tokenizer, messages, system: str | None = DEFAULT_SYSTEM) -> list[int]:
    """messages: list of (role, text) ending with a user turn. Returns ids ending in <|assistant|>."""
    ids = [EOT]
    if system:
        ids += [SYSTEM] + tokenizer.encode(clean(system)).ids + [END]
    for role, text in messages:
        ids += [ROLE_ID[role]] + tokenizer.encode(clean(text)).ids + [END]
    return ids + [ASSISTANT]


@torch.no_grad()
def reply(model, tokenizer, messages, device, system: str | None = DEFAULT_SYSTEM, max_new_tokens: int = 200,
          temperature: float = 0.7, top_p: float | None = 0.9, top_k: int | None = None,
          repetition_penalty: float = 1.1, generator: torch.Generator | None = None) -> tuple[str, bool]:
    """Generate one assistant reply. Returns (text, stopped) where stopped means it ended with <|end|>."""
    ids = encode_chat(tokenizer, messages, system)
    max_prompt = model.cfg.block_size - max_new_tokens
    if len(ids) > max_prompt:  # keep the system prompt, drop the oldest turns' tokens
        head = ids[:ids.index(END) + 1] if system else [EOT]
        ids = head + ids[-(max_prompt - len(head)):]
    idx = torch.tensor([ids], device=device)
    on_gpu = "cuda" in str(device)
    with torch.autocast(device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu):
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                             repetition_penalty=repetition_penalty, stop_ids=[END, EOT], generator=generator)
    new = out[0, len(ids):].tolist()
    stopped = bool(new) and new[-1] in (END, EOT)
    if stopped:
        new = new[:-1]
    return tokenizer.decode(new).strip(), stopped
