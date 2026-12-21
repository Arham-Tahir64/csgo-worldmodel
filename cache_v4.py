"""Create a reproducible train-only set of frozen V3 diffusion forecasts."""
import argparse
import hashlib
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from diffusion_decoder import euler_residual
from video_v3 import VideoV3
from video_v4 import HISTORY, HORIZON, recent, movement_target

BASE = ROOT / "checkpoints/video-v3.pt"
CACHE = ROOT / "v4/train.pt"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def build(path=CACHE, base=BASE, count=8192, batch_size=8):
    if path.exists():
        raise SystemExit(f"{path} already exists. Use a separate --cache for a new run.")
    sha = digest(base)
    saved = torch.load(base, weights_only=True, map_location="cpu")
    if saved["model_kind"] != "video_v3":
        raise ValueError("Expected V3 weights")
    model = VideoV3(saved).eval()
    data = CS2Windows("train", context=HISTORY, horizon=HORIZON)
    if not 1 <= count <= len(data) or batch_size < 1:
        raise ValueError("Invalid sample count or batch size")
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(137))[:count]
    rng = torch.Generator(device="cuda").manual_seed(137)
    path.parent.mkdir(exist_ok=True, parents=True)
    tensors = {}
    for start in range(0, count, batch_size):
        batch = default_collate([data[i] for i in indices[start:start+batch_size].tolist()])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            condition = model.prepare(recent(batch))
            noise = torch.randn(condition[0].shape, device="cuda", generator=rng)
            residual = euler_residual(model, noise, condition, 8)
        row = {k: batch[k] for k in ("context", "delta", "buttons", "target")}
        row.update(velocity=movement_target(batch["pose"]),
                   coarse=condition[0].reshape_as(batch["target"]).half().cpu(),
                   residual=residual.reshape_as(batch["target"]).half().cpu())
        for k, x in row.items():
            if k not in tensors:
                tensors[k] = x.new_empty((count, *x.shape[1:]))
            tensors[k][start:start+len(x)].copy_(x)
        if start % 512 == 0:
            print(f"Cached {start+len(noise)//HORIZON} / {count}", flush=True)
    if sha != digest(base):
        raise ValueError("V3 checkpoint changed during caching")
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(parent_hash=sha, indices=indices, tensors=tensors), tmp)
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    build(args.cache, args.base, args.count, args.batch_size)
