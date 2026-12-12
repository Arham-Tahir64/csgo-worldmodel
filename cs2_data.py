"""Random-access, match-disjoint CS2 world-model windows. Works with torch DataLoader."""
from functools import lru_cache
import json
from pathlib import Path
from bisect import bisect_right

import numpy as np

ROOT = Path(__file__).resolve().parent / "data"
REVISION = "2118d56506e5382ca70604e3771ad183bb7ed35a"
CACHE = ROOT / "prepared" / REVISION / "rgb8-v1"
VAE_REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"
LATENTS = ROOT / "latents" / REVISION / ("rgb8-v1-" + VAE_REVISION)
BUTTON_NAMES = ("forward", "back", "left", "right", "jump", "duck", "walk",
                "fire", "rightclick", "reload", "inspect", "use")


@lru_cache(maxsize=8)
def _open_clip(split, key, representation, frames):
    clip = CACHE / split / key
    with np.load(clip / "labels.npz", allow_pickle=False) as archive:
        labels = dict(archive)
    if representation == "latent":
        images = np.load(LATENTS / split / (key + ".npy"), mmap_mode="r")
        if images.shape != (frames, 4, 16, 28) or images.dtype != np.float16:
            raise ValueError(f"Invalid latent cache: {key}")
    else:
        images = np.memmap(clip / "rgb.u8", dtype=np.uint8, mode="r", shape=(frames, 128, 224, 3))
    return labels, images


class CS2Windows:
    """Four context frames, one target by default. Controls describe consecutive edges."""

    def __init__(self, split="train", context=4, horizon=1, representation="latent"):
        if split not in ("train", "val", "test") or min(context, horizon) < 1:
            raise ValueError("Choose an official split and positive context/horizon")
        if representation not in ("latent", "rgb"):
            raise ValueError("representation must be latent or rgb")
        self.split, self.context, self.horizon = split, context, horizon
        self.representation = representation
        self.clips, self.ends = [], []
        total = 0
        for clip in json.loads((CACHE / "index.json").read_text()):
            if clip["split"] != split:
                continue
            key = clip["key"]
            if representation == "latent" and not (LATENTS / split / (key + ".npy")).exists():
                raise FileNotFoundError(f"Run encode_data.py to prepare latents for {key}")
            with np.load(CACHE / split / key / "labels.npz", allow_pickle=False) as labels:
                bad = np.r_[0, np.cumsum(~labels["valid"])]
            edges = context + horizon - 1
            starts = np.flatnonzero(bad[edges:] == bad[:-edges])
            if len(starts):
                total += len(starts)
                self.clips.append((key, starts, clip["frames"]))
                self.ends.append(total)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, i):
        return self.window(i)

    def window(self, i, *, extra_context=0):
        """Keep the same targets and prepend history only if every added edge is valid."""
        if extra_context < 0:
            raise ValueError("Extra context must be nonnegative")
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        key, starts, frames = self.clips[j]
        start = int(starts[i - (self.ends[j - 1] if j else 0)])
        end = start + self.context + self.horizon
        split = end - self.horizon
        labels, images = _open_clip(self.split, key, self.representation, frames)
        if extra_context and start >= extra_context and labels["valid"][start-extra_context:start].all():
            start -= extra_context
        result = {k: labels[k][start:end - 1].copy() for k in ("delta", "buttons")}
        result["weapon"] = labels["weapon"][start:end - 1].astype(np.int64)
        result.update({k: labels[k][start:end].copy() for k in ("tick", "pose", "frame")})
        return dict(**result, key=key, context=images[start:split].copy(),
                    target=images[split:end].copy())
