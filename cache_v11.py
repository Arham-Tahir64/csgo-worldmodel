"""Record V10's paired latent forecasts before and after the frozen temporal filter."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cache_v4 import CACHE, digest
from cs2_data import CS2Windows, ROOT
from video_v4 import HISTORY, HORIZON
from video_v8 import VideoV8

BASE = ROOT / "checkpoints/video-v10.pt"
PAIRS = ROOT / "v4/temporal-pairs.pt"


@torch.inference_mode()
def build(args):
    if args.output.exists():
        raise SystemExit("Pair cache already exists")
    cache = torch.load(args.cache, map_location="cpu", mmap=True, weights_only=True)
    sha = digest(args.base)
    saved = torch.load(args.base, map_location="cpu", weights_only=True)
    if saved["model_kind"] != "video_v10" or not torch.equal(cache["indices"], saved["indices"]):
        raise ValueError("Expected V10 and the same training windows")
    model = VideoV8(saved).eval()
    ds = CS2Windows("train", context=HISTORY, horizon=HORIZON)
    rng = torch.Generator(device="cuda").manual_seed(211)
    indices = cache["indices"]
    tensors = {}
    for start in range(0, len(indices), 8):
        b = default_collate([ds[i] for i in indices[start:start+8].tolist()])
        noise = torch.randn(len(b["context"])*HORIZON, 4, 16, 28, device="cuda", generator=rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            filtered, inputs, velocity = model.forecast(b, noise)
            raw = model.mixer.spatial(*inputs)
        for name, x in (("raw", raw), ("filtered", filtered), ("velocity", velocity)):
            if name not in tensors:
                tensors[name] = torch.empty(len(indices), *x.shape[1:], dtype=torch.float16)
            tensors[name][start:start+8].copy_(x)
        if start % 1024 == 0:
            print(f"Paired forecasts {start}/{len(indices)}", flush=True)
    if digest(args.base) != sha:
        raise ValueError("Weights changed during caching")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".tmp")
    torch.save(dict(indices=indices, sha=sha, tensors=tensors), tmp)
    tmp.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=PAIRS)
    build(parser.parse_args())
