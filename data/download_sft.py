"""Phase 4a: download the chat (SFT) datasets into raw/sft/.

Usage (from the project root):
    python data/download_sft.py                # ~0.7 GB
    python data/download_sft.py --shards 1

Uses the same resumable, checksum-verified curl downloader as data/download.py.
All of these datasets are Apache-2.0.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download import fetch, remote_info, sha256_of  # noqa: E402

EVERYDAY = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
SMOL_SMOLTALK = "HuggingFaceTB/smol-smoltalk"  # SmolTalk cut down for <1B models: shorter replies
SMOLTALK = "HuggingFaceTB/smoltalk"
OASST = "OpenAssistant/oasst2"


def wanted_files(shards):
    yield "everyday", EVERYDAY, "data/train_sft-00000-of-00001.parquet"
    yield "everyday", EVERYDAY, "data/test_sft-00000-of-00001.parquet"
    for i in range(shards):
        yield "smol-smoltalk", SMOL_SMOLTALK, f"data/train-{i:05d}-of-00004.parquet"
    yield "smoltalk", SMOLTALK, "data/systemchats-30k/train-00000-of-00001.parquet"
    yield "oasst2", OASST, "data/train-00000-of-00001-88ba0162028a73fc.parquet"
    yield "oasst2", OASST, "data/validation-00000-of-00001-1deeef95c3248fe0.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("raw", "sft"))
    ap.add_argument("--shards", type=int, default=2, help="smol-smoltalk shards, of 4; each is ~230 MB (~115k conversations)")
    args = ap.parse_args()

    t_all = time.time()
    for source, repo, filename in wanted_files(args.shards):
        dest = os.path.join(args.out, source, *filename.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        size, sha = remote_info(repo, filename)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            print(f"[{source}] {filename}  {size / 1e6:,.1f} MB  (already present)", flush=True)
            continue
        t0 = time.time()
        part = fetch(f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}", dest, size)
        if sha and sha256_of(part) != sha:
            os.remove(part)
            raise SystemExit(f"checksum mismatch for {filename}; partial file removed, rerun to fetch again")
        os.replace(part, dest)
        dt = time.time() - t0
        print(f"[{source}] {filename}  {size / 1e6:,.1f} MB  ({dt:.0f}s, sha256 {'ok' if sha else 'n/a'})", flush=True)
    print(f"all SFT downloads done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
