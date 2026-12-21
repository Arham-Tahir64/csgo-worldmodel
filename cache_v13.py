"""Cache balanced training windows and frozen inputs to the recurrent transition."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cs2_data import CACHE, CS2Windows, ROOT
from video_v4 import HISTORY, HORIZON, recent
from video_v8 import VideoV8

BASE = ROOT / "checkpoints/video-v10.pt"
ROLLOUTS = ROOT / "v13/rollouts.pt"


def balanced(data, per_group):
    groups = []
    for key, starts, _ in data.clips:
        with np.load(CACHE / "train" / key / "labels.npz") as labels:
            i = starts + HISTORY - 1
            dist = np.linalg.norm(labels["pose"][i+HORIZON, :3]-labels["pose"][i, :3], axis=1)
            turn = labels["delta"][i[:, None]+np.arange(HORIZON), 0].cumsum(1)
            groups.append(np.where(abs(turn).max(1) >= 30, 3, np.digitize(dist, [15, 100])))
    groups = np.concatenate(groups)
    rng = np.random.default_rng(131)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(groups == g), per_group, replace=False)
                                       for g in range(4)]))
    return torch.from_numpy(selected), torch.from_numpy(groups[selected])


@torch.inference_mode()
def build(path, base, per_group):
    if path.exists():
        raise SystemExit(f"Cache exists at {path}")
    sha = digest(base)
    saved = torch.load(base, map_location="cpu", weights_only=True)
    if saved["model_kind"] != "video_v10":
        raise ValueError("V10 required")
    model = VideoV8(saved).eval()
    data = CS2Windows("train", context=HISTORY, horizon=HORIZON)
    indices, groups = balanced(data, per_group)
    print(f"{len(data)} train windows, selected {groups.bincount().tolist()}", flush=True)
    tensors = {}
    for start in range(0, len(indices), 32):
        b = default_collate([data[i] for i in indices[start:start+32].tolist()])
        inputs = {k: b[k].cuda() for k in ("context", "delta", "buttons", "weapon")}
        world = model.parent.world
        short = recent(inputs)
        context = short["context"].float()
        actions = world.actions(*(short[k] for k in ("delta", "buttons", "weapon")))
        states = world.imagine_states(context, actions)
        coarse = world.decoder(states.flatten(0, 1)).reshape_as(b["target"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = model.denoiser.memory.observe(inputs["context"].float(), inputs["delta"].float(),
                                                      inputs["buttons"])[-1]
        # The first imagined state uses only observed images and the first action.
        row = dict(first=states[:, 0], coarse=coarse, velocity=velocity,
                   last=context[:, -1], target=b["target"],
                   delta=b["delta"][:, -HORIZON:], buttons=b["buttons"][:, -HORIZON:])
        for k, x in row.items():
            if k not in tensors:
                tensors[k] = torch.empty(len(indices), *x.shape[1:], dtype=torch.float16)
            tensors[k][start:start+len(context)].copy_(x)
        if start % 4096 == 0:
            print(f"Prepared {start}/{len(indices)}", flush=True)
    if digest(base) != sha:
        raise ValueError("V10 changed during cache generation")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(sha=sha, indices=indices, groups=groups, tensors=tensors), tmp)
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROLLOUTS)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--per-group", type=int, default=8192)
    args = parser.parse_args()
    build(args.output, args.base, args.per_group)
