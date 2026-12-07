"""Cache scaled posterior means from the pinned Stable Diffusion VAE."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from diffusers import AutoencoderKL

from cs2_data import CACHE, LATENTS, ROOT, VAE_REVISION


@torch.inference_mode()
def encode(batch, follow):
    weights = ROOT / "vae" / VAE_REVISION
    if not (weights / "diffusion_pytorch_model.safetensors").is_file():
        from huggingface_hub import snapshot_download
        snapshot_download("stabilityai/sd-vae-ft-mse", revision=VAE_REVISION, local_dir=weights,
                          allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
    vae = AutoencoderKL.from_pretrained(weights, use_safetensors=True).eval()
    vae.to(device="cuda", dtype=torch.float16, memory_format=torch.channels_last)
    scale = vae.config.scaling_factor
    finished = set()
    while True:
        index = CACHE / "index.json"
        if index.exists():
            clips = json.loads(index.read_text())
        elif follow:
            clips = [json.loads(p.read_text()) for p in CACHE.glob("*/*/info.json")
                     if p.parent.name.startswith("match_")]
        else:
            raise FileNotFoundError("Run prepare_data.py first, or pass --follow while it runs")
        for clip in clips:
            key, split, frames = clip["key"], clip["split"], clip["frames"]
            if key in finished:
                continue
            path = LATENTS / split / (key + ".npy")
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                rgb = np.memmap(CACHE / split / key / "rgb.u8", mode="r", dtype=np.uint8,
                                shape=(frames, 128, 224, 3))
                with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                                    shape=(frames, 4, 16, 28))
                    try:
                        for i in range(0, frames, batch):
                            x = torch.from_numpy(rgb[i:i+batch].copy()).permute(0, 3, 1, 2)
                            x = x.to("cuda", dtype=torch.float16).div_(127.5).sub_(1)
                            z = (vae.encode(x).latent_dist.mean * scale).cpu().numpy()
                            if not np.isfinite(z).all():
                                raise ValueError(f"Nonfinite encoding in {key}, frame {i}")
                            out[i:i+batch] = z
                        out.flush()
                    finally:
                        del out
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            finished.add(key)
            if len(finished) % 25 == 0:
                print(f"Encoded {len(finished)} clips", flush=True)
        if index.exists() and len(finished) == len(json.loads(index.read_text())):
            break
        time.sleep(2)
    print(f"Latents ready for {len(finished)} clips. Scale {scale}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    encode(args.batch, args.follow)
