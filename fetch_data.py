"""Fetch pinned official CS2 Tiny manifests and the base media on demand."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import os
from pathlib import Path

import pyarrow.parquet as pq

from cs2_data import REVISION, ROOT
REPO = "ArnieRamesh/CounterStrike-Dataset"
MANIFEST = ROOT / "releases" / "tiny"


def fetch(verify=False):
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import hf_hub_download

    def download(name):
        return hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                               local_dir=ROOT, token=False)

    for name in ("matches", "clips", "shards", "train", "val", "test"):
        download(f"releases/tiny/{name}.parquet")
    shards = pq.read_table(MANIFEST / "shards.parquet").to_pylist()

    def fetch_shard(row):
        path = Path(download(row["file"]))
        if path.stat().st_size != row["bytes"]:
            raise ValueError(f"Size mismatch for {path}")
        if verify:
            metadata = ROOT / ".cache/huggingface/download" / (row["file"] + ".metadata")
            expected = metadata.read_text().splitlines()[1]
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {path}")
        print(f"Ready: {row['file']}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch_shard, shards))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check each base shard against its Hub SHA-256")
    fetch(parser.parse_args().verify)
