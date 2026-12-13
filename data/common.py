"""Shared Phase 1 helpers: special tokens, text cleaning, and one reader per data source.

Every reader yields cleaned document strings. Import from the project root:
    from data.common import SOURCES, SPECIAL_TOKENS
"""
import glob
import os
import re
import unicodedata

import pyarrow.parquet as pq

# Reserved up front so chat fine-tuning (Phase 4) needs no vocabulary change. IDs are 0..5.
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>", "<|system|>", "<|end|>"]
EOT = "<|endoftext|>"

RAW_DIR = "raw"
MIN_CHARS = 50

# Cosmopedia-v2 audiences we keep: plain, simple explanations. Measured on shard 0 (by chars):
# middle_school 36%, college 42%, general 11%, children 3%, young_children 2%, others ~6%.
# Keeping the four simple ones leaves ~52% of each shard (~750M chars).
COSMO_AUDIENCES = {"young_children", "children", "middle_school_students", "general"}

_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_MANY_SPACES = re.compile(r"[ \t]{2,}")

# Typographic characters mapped to plain ASCII so the small 8k vocabulary isn't spent on variants.
_ASCII_MAP = str.maketrans({
    " ": " ",   # non-breaking space
    "‘": "'", "’": "'",
    "“": '"', "”": '"',
    "–": "-",   # en dash
    "—": " - ", # em dash
    "…": "...",
    "​": "", "‌": "", "‍": "", "﻿": "",  # zero-width characters / BOM
})


def clean(text: str) -> str:
    """Normalize unicode and whitespace; strip any literal special-token strings."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ASCII_MAP)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPECIAL_RE.sub("", text)
    text = _MANY_SPACES.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


# Simple Wikipedia: everything from one of these headings onward is references / links / categories.
_WIKI_TAIL_HEADINGS = {
    "references", "other websites", "related pages", "notes", "sources", "gallery",
    "further reading", "external links", "bibliography", "footnotes", "citations",
}
_WIKI_SENTENCE_END = (".", "!", "?", '"', "'", ")")
WIKI_MIN_CHARS = 150  # drops one-line stubs ("X is a commune in ...")


def clean_wiki(text: str) -> str:
    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if s.lower() in _WIKI_TAIL_HEADINGS:
            break
        if s.startswith(("{|", "|", "!")):  # leftover table markup
            continue
        kept.append(line)
    # category lines ("1922 births", "English painters") trail the article without punctuation
    while kept and not kept[-1].strip().endswith(_WIKI_SENTENCE_END):
        kept.pop()
    text = "\n".join(kept)
    text = text.replace("(; ", "(").replace("(, ", "(").replace(" ()", "").replace("()", "")
    return text


# --------------------------------------------------------------------------- readers

def _read_tinystories():
    path = os.path.join(RAW_DIR, "tinystories", "TinyStoriesV2-GPT4-train.txt")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        buf = ""
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(EOT)
            buf = parts.pop()  # last piece may be an unfinished story
            yield from parts
        if buf.strip():
            yield buf


def _read_simplewiki():
    path = os.path.join(RAW_DIR, "simplewiki", "20231101.simple", "train-00000-of-00001.parquet")
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            body = clean_wiki(text)
            if len(body) >= WIKI_MIN_CHARS:
                yield f"{title}\n\n{body}"


def _read_cosmopedia():
    paths = sorted(glob.glob(os.path.join(RAW_DIR, "cosmopedia", "cosmopedia-v2", "*.parquet")))
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=["text", "audience"]):
            for text, aud in zip(batch.column("text").to_pylist(), batch.column("audience").to_pylist()):
                if COSMO_AUDIENCES is None or aud in COSMO_AUDIENCES:
                    yield text


def _cleaned(reader):
    def gen():
        for doc in reader():
            doc = clean(doc)
            if len(doc) >= MIN_CHARS:
                yield doc
    return gen


SOURCES = {
    "tinystories": _cleaned(_read_tinystories),
    "cosmopedia": _cleaned(_read_cosmopedia),
    "simplewiki": _cleaned(_read_simplewiki),
}
