"""Download BLiMP (67 grammar tests x 1,000 sentence pairs) and write eval_data/blimp.jsonl.

Each pair is a grammatical and an ungrammatical sentence that differ minimally, e.g.
    good: "Katherine can't help herself."   bad: "Katherine can't help himself."
A model passes a pair when it assigns the good sentence a higher probability (evaluation.py).

Usage (from the project root):  python data/prepare_blimp.py
"""
import glob
import json
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Xet transfers are very slow on this machine

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

RAW = os.path.join("raw", "blimp")
OUT = os.path.join("eval_data", "blimp.jsonl")


def main():
    for attempt in range(1, 11):  # retry through Wi-Fi drops; finished files are skipped on retry
        try:
            snapshot_download("nyu-mll/blimp", repo_type="dataset", allow_patterns="*.parquet", local_dir=RAW)
            break
        except Exception as e:  # noqa: BLE001
            print(f"download attempt {attempt} failed ({type(e).__name__}); retrying in 15s", flush=True)
            time.sleep(15)
    else:
        raise SystemExit("BLiMP download failed 10 times")

    files = sorted(glob.glob(os.path.join(RAW, "*", "*.parquet")))
    assert len(files) == 67, f"expected 67 BLiMP files, found {len(files)}"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for path in files:
            t = pq.read_table(path, columns=["UID", "field", "linguistics_term", "pair_id",
                                             "sentence_good", "sentence_bad"]).to_pylist()
            for r in t:
                f.write(json.dumps({"uid": r["UID"], "field": r["field"], "term": r["linguistics_term"],
                                    "pair_id": r["pair_id"], "good": r["sentence_good"],
                                    "bad": r["sentence_bad"]}) + "\n")
                n += 1
    print(f"wrote {OUT}: {n:,} pairs from {len(files)} tests")


if __name__ == "__main__":
    main()
