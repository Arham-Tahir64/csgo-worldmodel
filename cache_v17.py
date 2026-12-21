"""Paired V15 training forecasts immediately after diffusion and after both filters."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cache_v13 import ROLLOUTS
from cs2_data import CS2Windows, ROOT
from video_v4 import HISTORY, HORIZON
from video_v13 import RecurrentVideo

BASE = ROOT / "checkpoints/video-v15.pt"
PAIRS = ROOT / "v13/v15-pairs.pt"


@torch.inference_mode()
def build(path, base):
    if path.exists():
        raise SystemExit(f"Cache exists at {path}")
    sha = digest(base)
    saved = torch.load(base, map_location="cpu", weights_only=True)
    cache = torch.load(ROLLOUTS, map_location="cpu", mmap=True, weights_only=True)
    if (saved["model_kind"] != "video_v15" or cache["sha"] != saved["v10_hash"]
            or not torch.equal(cache["indices"], saved["indices"])):
        raise ValueError("Expected V15 and matching recurrent cache")
    model = RecurrentVideo(saved).eval()
    ds = CS2Windows("train", context=HISTORY, horizon=HORIZON)
    rng = torch.Generator(device="cuda").manual_seed(171)
    groups = cache["groups"]
    # Sorted indices are randomly sampled within each group, then restored to disk order.
    sampler = torch.Generator().manual_seed(171)
    rows = []
    for g in range(4):
        pool = torch.where(groups == g)[0]
        rows.append(pool[torch.randperm(len(pool), generator=sampler)[:2048]])
    rows = torch.cat(rows).sort().values
    indices = cache["indices"][rows]
    tensors = {k: cache["tensors"][k][rows] for k in ("last", "delta", "velocity", "target")}
    for start in range(0, len(indices), 8):
        batch = default_collate([ds[i] for i in indices[start:start+8].tolist()])
        inputs = {k: batch[k] for k in ("context", "buttons", "delta", "weapon")}
        noise = torch.randn(len(batch["context"])*HORIZON, 4, 16, 28, device="cuda", generator=rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            filtered, args, _ = model.forecast(inputs, noise, .75, transition=model.recurrent_base)
        for key, x in (("source", args[0]), ("filtered", filtered)):
            if key not in tensors:
                tensors[key] = torch.empty(len(indices), *x.shape[1:], dtype=torch.float16)
            tensors[key][start:start+8].copy_(x)
        if start % 1024 == 0:
            print(f"V15 pairs {start}/{len(indices)}", flush=True)
    if digest(base) != sha:
        raise ValueError("V15 changed during cache generation")
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(sha=sha, indices=indices, tensors=tensors), tmp)
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=PAIRS)
    args = parser.parse_args()
    build(args.output, args.base)
