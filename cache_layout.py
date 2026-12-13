"""Cache only 8x14 layout estimates from each frozen diffusion step on training data."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cache_v4 import CACHE
from cs2_data import CS2Windows, ROOT
from diffusion_decoder import euler_residual
from video_v3 import VideoV3
from video_v4 import HISTORY, HORIZON, recent

LAYOUT = ROOT / "v4/layout.pt"


@torch.inference_mode()
def build(path, source, checkpoint):
    if path.exists():
        raise SystemExit(f"Cache exists at {path}")
    cache = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["parent_hash"] != cache["parent_hash"] or not torch.equal(cache["indices"], saved["indices"]):
        raise ValueError("Training data does not match the model")
    parent = VideoV3(saved["v4"]["parent"]).eval()
    ds = CS2Windows("train", context=HISTORY, horizon=HORIZON)
    indices = cache["indices"]
    rng = torch.Generator(device="cuda").manual_seed(137)
    layouts = torch.empty(len(indices), 8, HORIZON, 4, 8, 14, dtype=torch.float16)
    for start in range(0, len(indices), 8):
        batch = default_collate([ds[i] for i in indices[start:start+8].tolist()])
        estimates, levels = [], []

        def capture(z, sigma, *args):
            clean = parent(z, sigma, *args)
            estimates.append(F.avg_pool2d(args[0]+clean, 2))
            levels.append(sigma[0, 0, 0, 0])
            return clean

        with torch.autocast("cuda", dtype=torch.bfloat16):
            condition = parent.prepare(recent(batch))
            noise = torch.randn(condition[0].shape, device="cuda", generator=rng)
            euler_residual(capture, noise, condition, 8)
        layouts[start:start+8].copy_(torch.stack(estimates, 0).reshape(8, -1, HORIZON, 4, 8, 14).transpose(0, 1))
        if start % 1024 == 0:
            print(f"Layout cache {start}/{len(indices)}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    torch.save(dict(layouts=layouts, sigma=torch.stack(levels).cpu(), indices=indices,
                    parent_hash=saved["parent_hash"]), tmp)
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=LAYOUT)
    parser.add_argument("--base", type=Path, default=ROOT / "checkpoints/video-v7.pt")
    args = parser.parse_args()
    build(args.output, args.cache, args.base)
