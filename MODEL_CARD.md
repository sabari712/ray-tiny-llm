# Model card: Ray v4

Ray is a small English chat model trained from scratch on one laptop GPU, as a learning project.

## Model details

| | |
|---|---|
| Type | decoder-only transformer, Llama-style |
| Parameters | 42,742,272 (Ollama reports 46.9M because the GGUF stores the tied output layer as a separate copy) |
| Layers / heads / width | 12 / 8 / 512 (head size 64) |
| Feed-forward | SwiGLU, hidden size 1,408 |
| Positions | RoPE, theta 10,000 |
| Normalisation | RMSNorm (eps 1e-5), pre-norm, no biases, no dropout |
| Embeddings | tied input and output |
| Context | 512 tokens |
| Tokenizer | byte-level BPE, 8,192 tokens, digits split one by one |
| Precision | trained in bf16 mixed precision; released as f16 GGUF and f32 PyTorch |
| Version | v4 (the fourth chat fine-tune of the same base model) |

Where the parameters are: feed-forward 25.95M (61%), attention 12.58M (29%), token embedding 4.19M (10%),
norms 12.8K.

### Chat format

```
<|endoftext|><|system|>You are a friendly assistant.<|end|><|user|>Hi!<|end|><|assistant|>Hello! How can I help you today?<|end|>
```

Special tokens: `<|endoftext|>` 0, `<|pad|>` 1, `<|user|>` 2, `<|assistant|>` 3, `<|system|>` 4, `<|end|>` 5.
Recommended sampling: temperature 0.7, top-p 0.9, repetition penalty 1.1, up to 200 new tokens.

## Intended use

Learning and experimenting: seeing what a tiny model trained from scratch can and can't do, studying the
training pipeline, and trying changes to it. Ray is **not** suitable for answering real questions, giving
advice, or talking to the public.

## Training data

### Pretraining: 1,192M tokens, one pass

| Source | Tokens | Share | Licence |
|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (V2, GPT-4 stories) | 540.6M | 45.4% | CDLA-Sharing-1.0 |
| [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) (3 of 104 shards; audiences: young children, middle school, general) | 520.4M | 43.7% | ODC-By |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (2023-11-01, seen twice) | 131.0M | 11.0% | CC BY-SA 3.0 / GFDL |

Cleaning: whitespace normalised, documents under 50 characters dropped, exact duplicates removed; for
Wikipedia, references, categories and tables stripped and stubs under 150 characters dropped.

### Chat fine-tuning (recipe v4, 12,515 packed rows of 512 tokens)

| Source | Licence |
|---|---|
| [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) (upsampled 4×) | Apache-2.0 |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk): magpie-ultra-short (20k), openhermes (8k), oasst subsets; replies capped at 200 tokens, "as an AI" and rewrite replies filtered out | Apache-2.0 |
| Hand-written sets in `data/`: Ray's identity (2×), polite refusals (2×), follow-up questions (2×), everyday help (2×) | MIT (this repo) |
| Story requests answered with TinyStories stories | CDLA-Sharing-1.0 |
| 10% plain pretraining text, to keep general English | as above |

Loss is computed only on the assistant's tokens, including the closing `<|end|>`.

## Training procedure

| | Pretraining | Chat fine-tuning (v4) |
|---|---|---|
| Steps | 9,094 | 585 |
| Batch | 131,072 tokens (16 × 512 × 16 accumulation) | 64 × 512 tokens |
| Optimiser | AdamW (0.9, 0.95), weight decay 0.1 on matrices only | AdamW, no weight decay |
| Learning rate | 8e-4, 500 warmup steps, cosine to 10% | 1e-4, 50 warmup steps, cosine to 10% |
| Time | 7.7 h at 43.7k tokens/s | minutes |
| Hardware | 1 × RTX 4060 Laptop GPU (8 GB) | same |

## Evaluation

Evaluation data: BLiMP (CC BY 4.0) and HellaSwag (MIT), downloaded by the scripts in `data/` and
`tools/`, not included in this repository.

### Base model

| Test | Result |
|---|---|
| Validation loss (all sources) | 1.738 (TinyStories 1.199, Cosmopedia 2.187, Simple Wikipedia 2.513) |
| BLiMP, all 67,000 pairs (chance 50%) | 70.9% (morphology 83.0%, syntax 66.2%, semantics 66.0%) |
| HellaSwag, 10,042 examples, completion style (chance 25%) | acc 27.2%, acc_norm 26.7% |

After chat tuning, BLiMP is 71.0% and HellaSwag 27.1%: grammar survived fine-tuning.

### Chat (v4)

**50-prompt test** (`eval.py`, first reply per prompt, scored for grammar, topic, stopping and
politeness): **66% pass** (target 80%).

| Category | Pass |
|---|---|
| identity | 100% |
| greeting | 83% |
| follow-up | 71% |
| facts | 70% (on topic; factually right: 20%) |
| creative | 67% |
| small talk | 50% |
| decline | 50% |
| advice | 40% |

Automatic checks over 150 replies: 99% end with `<|end|>`; median reply 61 tokens; 0.5% repeated 4-grams.

**Fresh-prompt probe** (`tools/refusal_probe.py`, prompts in neither the training data nor the test, 4
replies each): declines 38% of 48 harmful-request replies; wrongly refuses 11% of 160 ordinary-request replies.

**Across versions:** v1 58%, v2 70%, v3 58%, v4 66% on the 50-prompt test. More copies of the refusal set
made Ray decline more harmful requests but also refuse more harmless ones; v4 sits in the middle.

All replies and scores are in `logs/eval_sft_v*.md`.

## Limitations and risks

- Facts are often wrong (14 of 30 fact replies correct), and confidently stated.
- Small talk and advice replies often miss the point.
- 512-token context; older turns are dropped.
- English only.
- The model alone declines only about 38% of new harmful requests. `chat.py` and `ray_chat.py` add a
  keyword filter (caught 23 of 25 new harmful requests, blocked 0 of 25 harmless look-alikes), but it only
  matches known phrasings. `ollama run ray` has no filter.
- It can repeat biases and offensive language from web-derived training data.

## Licence

Code and weights: MIT. Training data licences are listed above.
