"""Phase 1a: download the raw pretraining datasets into raw/.

Usage (from the project root):
    python data/download.py                 # everything (~6 GB)
    python data/download.py --cosmo-shards 1

Built for a flaky Wi-Fi connection:
  * downloads with curl into <file>.part and resumes from where it stopped (HTTP Range)
  * retries forever on timeouts, DNS failures and stalls (< 20 KB/s for 60 s)
  * never deletes partial progress; verifies the finished file's SHA-256 against Hugging Face
(The huggingface_hub downloader deleted 700 MB of progress after a Wi-Fi drop, and its Xet path
ran at ~0.4 MB/s here, so it is only used for the small metadata lookups.)
"""
import argparse
import hashlib
import os
import subprocess
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi  # noqa: E402


def wanted_files(cosmo_shards):
    yield "simplewiki", "wikimedia/wikipedia", "20231101.simple/train-00000-of-00001.parquet"
    for i in range(cosmo_shards):
        yield "cosmopedia", "HuggingFaceTB/smollm-corpus", f"cosmopedia-v2/train-{i:05d}-of-00104.parquet"
    yield "tinystories", "roneneldan/TinyStories", "TinyStoriesV2-GPT4-train.txt"


def remote_info(repo, filename):
    """(size, sha256) of a dataset file on Hugging Face, retrying through network drops."""
    api = HfApi()
    while True:
        try:
            info = api.get_paths_info(repo, [filename], repo_type="dataset")[0]
            lfs = info.lfs
            sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
            return info.size, sha
        except Exception as e:  # noqa: BLE001 - any network error: wait and retry
            print(f"  metadata lookup failed ({type(e).__name__}); retrying in 15s", flush=True)
            time.sleep(15)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, size):
    part = dest + ".part"
    attempt = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == size:
            break
        if have > size:  # should not happen; start over rather than keep a bad file
            os.remove(part)
            continue
        attempt += 1
        if attempt > 1:
            print(f"  resuming at {have / 1e6:,.0f} / {size / 1e6:,.0f} MB (attempt {attempt})", flush=True)
        cmd = ["curl", "-L", "-sS", "--fail", "-C", "-",
               "--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "60",
               "-o", part, url]
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"  curl stopped (exit {rc}); retrying in 10s", flush=True)
            time.sleep(10)
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    ap.add_argument("--cosmo-shards", type=int, default=3)
    args = ap.parse_args()

    t_all = time.time()
    for source, repo, filename in wanted_files(args.cosmo_shards):
        dest = os.path.join(args.out, source, *filename.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        size, sha = remote_info(repo, filename)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            print(f"[{source}] {filename}  {size / 1e6:,.0f} MB  (already present)", flush=True)
            continue
        t0 = time.time()
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
        part = fetch(url, dest, size)
        if sha and sha256_of(part) != sha:
            os.remove(part)
            raise SystemExit(f"checksum mismatch for {filename}; partial file removed, rerun to fetch again")
        os.replace(part, dest)
        dt = time.time() - t0
        print(f"[{source}] {filename}  {size / 1e6:,.0f} MB  ({dt:.0f}s, {size / 1e6 / max(dt, 1):.1f} MB/s, "
              f"sha256 {'ok' if sha else 'n/a'})", flush=True)
    print(f"all downloads done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
