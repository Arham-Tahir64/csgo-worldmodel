"""Train the causal video adapter on cached 8 fps sequences."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from cs2_data import CACHE, ROOT, CS2Windows
from turn_probe import TurnProbe
from video_model import CONTEXT, HORIZON, VideoModel


def turning_indices(dataset):
    """Find training windows that turn 30 degrees or more during imagination."""
    selections = []
    offset = 0
    for key, starts, _ in dataset.clips:
        with np.load(CACHE / dataset.split / key / "labels.npz") as labels:
            yaw = labels["delta"][:, 0]
        edges = starts[:, None] + dataset.context - 1 + np.arange(dataset.horizon)
        peak = np.abs(yaw[edges].cumsum(1)).max(1)
        selections.append(np.flatnonzero(peak >= 30) + offset)
        offset += len(starts)
    indices = torch.from_numpy(np.concatenate(selections))
    if not len(indices):
        raise ValueError("No turning clips in training cache")
    return indices


def train(args):
    path = args.checkpoint
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or another --checkpoint.")
    torch.manual_seed(17)
    rng = torch.Generator().manual_seed(17)
    saved = torch.load(path if args.resume else args.base, weights_only=True, map_location="cpu")
    if saved["model_kind"] != ("video" if args.resume else "diffusion"):
        raise SystemExit("Start from a reference diffusion checkpoint or resume a video checkpoint")
    video = VideoModel(saved)
    ema = deepcopy(video.adapter).eval().requires_grad_(False)
    probe = TurnProbe().cuda().eval().requires_grad_(False)
    probe.load_state_dict(saved["probe"] if args.resume else torch.load(
        ROOT / "checkpoints/turn-probe.pt", map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(video.adapter.parameters(), lr=1e-4, fused=True)
    start = 0
    if args.resume:
        start = saved["step"]
        video.adapter.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    if start >= args.steps:
        raise SystemExit(f"Already at step {start}. Increase --steps to continue.")
    dataset = CS2Windows("train", context=CONTEXT, horizon=HORIZON)
    turns = turning_indices(dataset)
    print(f"{len(turns)} turning windows, {len(dataset)} total. "
          f"{sum(p.numel() for p in video.adapter.parameters()):,} trainable parameters", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    clock = perf_counter()
    for step in range(start + 1, args.steps + 1):
        focused = args.batch_size // 2
        selected = turns[torch.randint(len(turns), (focused,), generator=rng)]
        random = torch.randint(len(dataset), (args.batch_size - focused,), generator=rng)
        batch = default_collate([dataset[i] for i in torch.cat((selected, random)).tolist()])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = video.loss(batch, probe)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(video.adapter.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), video.adapter.parameters()):
                avg.lerp_(param, max(.01, 1 / step))
        if step == start + 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step}  loss {loss.item():.4f}  elapsed {perf_counter()-clock:.1f}s  "
                  f"peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB  "
                  f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
        if step % 500 == 0 or step == args.steps:
            tmp = path.with_suffix(".pt.tmp")
            torch.save(dict(model_kind="video", reference=True, step=step, world=video.world.state_dict(),
                            decoder=video.decoder.state_dict(), probe=probe.state_dict(),
                            model=video.adapter.state_dict(), ema=ema.state_dict(),
                            optimizer=opt.state_dict(), sampler=rng.get_state(),
                            cuda_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "checkpoints/diffusion-ref-extended.pt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("Steps and batch size must be positive")
    train(args)
