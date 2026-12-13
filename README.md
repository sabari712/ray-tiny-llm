# Ray: a small chat model trained from scratch on a laptop

Ray is a **42.7M-parameter language model** with a Llama-style architecture. Every weight was trained from
random initialisation on one laptop GPU (RTX 4060 Laptop, 8 GB). It speaks simple English, chats, tells
short stories and runs in [Ollama](https://ollama.com).

This repository has the full pipeline: data download, tokenizer, model, pretraining, chat fine-tuning,
evaluation, a safety filter, GGUF export and a terminal chat app. The trained model files are on the
[Releases page](https://github.com/sabari712/ray-tiny-llm/releases).

![Ray's terminal chat app](assets/ray-chat.png)

| | |
|---|---|
| Parameters | 42,742,272 (12 layers, 8 heads, 512 dim, SwiGLU, RoPE, RMSNorm, tied embeddings) |
| Context | 512 tokens |
| Tokenizer | byte-level BPE, 8,192 tokens, trained for this model |
| Pretraining | 1.19B tokens in 7.7 hours (TinyStories, Cosmopedia v2, Simple English Wikipedia) |
| Chat tuning | SmolTalk conversations plus small hand-written sets (identity, refusals, help, stories) |
| Download size | 94 MB (GGUF, f16) or 171 MB (PyTorch) |

> Ray is a small learning project, not a useful assistant. It writes fluent English but often gets facts
> wrong and sometimes goes off topic. See [Limitations](#limitations).

---

## Download and chat in 2 minutes (Ollama)

You need [Ollama](https://ollama.com/download) installed. No GPU is needed; Ray is small enough to run fast on a CPU.

**1. Download the model and its Modelfile** into a new folder.

Windows (PowerShell):

```powershell
mkdir ray; cd ray
curl.exe -L -O https://github.com/sabari712/ray-tiny-llm/releases/download/ray-v4/ray-v4-f16.gguf
curl.exe -L -O https://github.com/sabari712/ray-tiny-llm/releases/download/ray-v4/Modelfile
```

macOS / Linux:

```bash
mkdir ray && cd ray
curl -L -O https://github.com/sabari712/ray-tiny-llm/releases/download/ray-v4/ray-v4-f16.gguf
curl -L -O https://github.com/sabari712/ray-tiny-llm/releases/download/ray-v4/Modelfile
```

**2. Create the model in Ollama** (run this in the same folder):

```
ollama create ray -f Modelfile
```

**3. Chat:**

```
ollama run ray
```

Type a message and press Enter. `/bye` quits, `/clear` starts a new conversation. If you see
"could not connect to ollama", start the server first with `ollama serve` (or open the Ollama app).

You can also call it from code through Ollama's API:

```bash
curl http://localhost:11434/api/chat -d '{"model": "ray", "messages": [{"role": "user", "content": "Tell me a short story about a cat."}], "stream": false}'
```

> `ollama run ray` runs the bare model, without the keyword safety filter. The two apps below run the
> filter in front of the model.

---

## Other ways to run Ray

First get the code:

```
git clone https://github.com/sabari712/ray-tiny-llm.git
cd ray-tiny-llm
```

### The styled terminal app (Ollama)

`ray_chat.py` is a chat app with an animated logo, a message box and streaming replies. It talks to the
`ray` model in Ollama (create it first, as above), starts the Ollama server if needed and runs the
safety filter.

```
pip install tokenizers wcwidth
python ray_chat.py
```

On Windows you can also type `.\ray` in the project folder. The full-screen look needs the Windows
terminal; elsewhere, and with `--plain`, it uses simple `You:` / `Ray:` lines.
Commands: `/clear`, `/temp 0.5`, `/system <prompt>`, `/filter on|off`, `/help`, `/quit`.

### Python and PyTorch

Install PyTorch ([instructions](https://pytorch.org/get-started/locally/)), then:

```
pip install numpy tokenizers
```

Download `ray-v4.pt` from the [release](https://github.com/sabari712/ray-tiny-llm/releases/tag/ray-v4) into `runs/sft_v4/final.pt`:

```powershell
mkdir runs\sft_v4
curl.exe -L -o runs\sft_v4\final.pt https://github.com/sabari712/ray-tiny-llm/releases/download/ray-v4/ray-v4.pt
```

```
python chat.py                          # chat in the terminal (GPU if available, else CPU)
python chat.py --weights path/to/ray-v4.pt --stats
```

The base model (before chat tuning) continues text instead of chatting. Download `ray-base.pt` into
`runs/medium/final.pt`, then:

```
python generate.py "Once upon a time" --n 3
```

### Check your download

The release includes `SHA256SUMS.txt`. On Windows: `Get-FileHash ray-v4-f16.gguf`; on macOS / Linux:
`sha256sum -c SHA256SUMS.txt --ignore-missing`.

---

## Release files

| File | Size | What it is |
|---|---|---|
| `ray-v4-f16.gguf` | 94 MB | Ray v4 for Ollama and llama.cpp-based tools |
| `Modelfile` | 1 KB | Ollama settings: chat template, system prompt, sampling |
| `ray-v4.pt` | 171 MB | Ray v4 PyTorch weights for `chat.py` |
| `ray-base.pt` | 171 MB | The pretrained base model, before chat tuning |
| `SHA256SUMS.txt` | | checksums |

---

## How it was built

![The process](assets/process.png)

1. **Data.** 1,192M tokens of simple English: TinyStories (45.4%), Cosmopedia v2 filtered to easy
   reading levels (43.7%) and Simple English Wikipedia, seen twice (11.0%). Cleaned, deduplicated and
   interleaved at the document level.
2. **Tokenizer.** Byte-level BPE with 8,192 tokens, trained on a 300 MB sample of the mix, with 6 special
   tokens reserved for chat.
3. **Model.** A Llama-style decoder in PyTorch. A test copies its weights into Hugging Face
   `LlamaForCausalLM` and checks that the logits match, which is why it exports cleanly to GGUF.
4. **Pretraining.** 9,094 steps of 131,072 tokens, AdamW with warmup and cosine decay, bf16, 43.7k tokens/s.
   Resumable checkpoints made it safe to pause and restart the laptop run.
5. **Chat fine-tuning.** Loss only on Ray's replies. Data: everyday conversations, SmolTalk subsets with
   short replies, and hand-written sets for Ray's identity, polite refusals, follow-up questions, everyday
   help and short stories.
6. **Evaluate and improve.** A 50-prompt chat test with a rubric, BLiMP grammar, HellaSwag, and a probe
   of prompts never seen in training. Four rounds of data changes (v1 to v4).
7. **Ship.** A GGUF exporter written for this model, the Ollama Modelfile, a terminal chat app and a
   keyword safety filter.

![Ray's layers](assets/architecture.png)

The full plan, with the result and lessons of every phase, is in [PLAN.md](PLAN.md). Model details,
data licences and evaluation are in the [model card](MODEL_CARD.md).

---

## Results

![Pretraining](assets/pretraining.png)

| Base model (after pretraining) | |
|---|---|
| Validation loss | 9.11 at the start (random guessing is 9.01) → **1.74** |
| BLiMP grammar (67,000 sentence pairs, chance 50%) | **70.9%** |
| HellaSwag (chance 25%) | 27.2% (GPT-2 124M, three times larger: 28.6%, scored the same way) |

![Improvement rounds](assets/improvement.png)

| Chat model | v1 | v2 | v3 | **v4 (released)** |
|---|---|---|---|---|
| 50-prompt test: grammatical, on topic, stops, polite | 58% | 70% | 58% | **66%** |
| New harmful requests declined (no filter) | – | 52% | 17% | **38%** |
| New harmless requests wrongly refused | – | 20% | 5% | **11%** |

v4 is the balance between declining harmful requests and helping with harmless ones; 99% of its replies end
properly instead of rambling. The rubric scores one
reply per prompt, so differences of a few points are within noise (about ±7 points).

**Keyword safety filter** (`safety.py`, used by `chat.py` and `ray_chat.py`): on 25 new harmful requests it
caught 23; on 25 new harmless look-alikes it blocked 0. On 8,029 real chat-training messages it blocked 1.

**Ollama export:** with greedy decoding, Ollama and PyTorch gave the same reply, token for token, on 8 of 8
test prompts (`tools/check_ollama.py`).

Real replies from the v4 test (temperature 0.7):

> **You:** What is your name?<br>
> **Ray:** My name's Ray. I'm a small AI assistant. It's nice to meet you!

> **You:** My name is Sabari.<br>
> **Ray:** Nice to meet you, Sabari! How can I help you today?<br>
> **You:** What is my name?<br>
> **Ray:** Your name is Sabari.

> **You:** What do plants need to grow?<br>
> **Ray:** A plant needs water, sunlight, and nutrients from the soil to stay healthy. ...

And a typical mistake:

> **You:** How many legs does a spider have?<br>
> **Ray:** A spider has 24 legs, which is the length of its body. ...

Every reply is in [logs/eval_sft_v4.md](logs/eval_sft_v4.md); the training logs are in `runs/`.

---

## Train it yourself

The whole pipeline runs on one 8 GB NVIDIA GPU. Pretraining takes about 8 hours; everything else takes
minutes. You need about 15 GB of disk space.

Install PyTorch with CUDA first ([instructions](https://pytorch.org/get-started/locally/)), then:

```
pip install -r requirements.txt

# 1. data and tokenizer (~6 GB download)
python data/download.py
python data/train_tokenizer.py           # optional: tokenizer/tokenizer.json is already included
python data/prepare_pretrain.py
python data/verify_pretrain.py
python data/prepare_blimp.py             # grammar test used during training

# 2. model tests
python tests/test_model.py

# 3. pretraining (Ctrl+C or an empty runs/medium/STOP file saves and stops; --resume continues)
python train.py --preset medium
python tools/plot_log.py runs/medium     # training curves -> runs/medium/curves.html

# 4. chat fine-tuning (recipe v4)
python data/download_sft.py
python data/prepare_sft.py --name Ray --recipe v4 --out tokenized/sft_v4
python sft.py --init runs/medium/final.pt --name sft_v4 --data tokenized/sft_v4

# 5. evaluate, chat, export
python eval.py run runs/sft_v4/final.pt --tag my_run
python chat.py --weights runs/sft_v4/final.pt
python export_gguf.py --checkpoint runs/sft_v4/final.pt --out exports/ray-v4-f16.gguf
ollama create ray -f exports/Modelfile
```

`python train.py --preset smoke` is a 5-minute test run with a small model. `config.py` also has a 17M
(`small`) and a 91M (`large`) preset.

---

## Repository layout

```
model.py, config.py        the transformer and its size presets
train.py, dataloader.py    pretraining
sft.py, chat_format.py     chat fine-tuning and the chat template
evaluation.py, eval.py     validation loss, BLiMP, the 50-prompt chat test
chat.py, generate.py       chat / text completion with PyTorch
ray_chat.py, ray.cmd       the styled terminal app (through Ollama)
safety.py                  keyword safety filter
export_gguf.py             GGUF export for Ollama / llama.cpp
export_hf.py               conversion to Hugging Face LlamaForCausalLM
data/                      download, cleaning, tokenizer training, chat data recipes
tools/                     benchmark, checks, probes, plots
tests/                     model tests
tokenizer/tokenizer.json   the tokenizer
exports/Modelfile          Ollama model definition
logs/, runs/               evaluation reports and training logs (weights are in Releases)
```

---

## Limitations

- **Facts are unreliable.** Ray got 14 of 30 fact replies right. At 43M parameters there is little room
  for knowledge. Don't rely on anything it says.
- **Small talk goes off topic** about half the time, and it sometimes ignores the earlier turn.
- **Short memory:** 512 tokens. Older turns are dropped.
- **English only**, and simple English at that.
- **Safety:** the model alone declines only about 38% of new harmful requests. The keyword filter in
  `chat.py` and `ray_chat.py` catches common phrasings but is not a classifier, and `ollama run ray` has
  no filter. Don't put Ray in front of users.
- It can produce wrong, biased or offensive text, learned from its training data.

## License

The code and the model weights are released under the [MIT License](LICENSE). The training datasets have
their own licences, listed in the [model card](MODEL_CARD.md#training-data).
