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
from video_v3 import VideoV3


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
    kind = "video_v3" if args.v3 else "video"
    source = "video" if args.v3 else "diffusion"
    if saved["model_kind"] != (kind if args.resume else source):
        raise SystemExit(f"Expected {kind if args.resume else source} checkpoint. Check --v3 and --resume.")
    video = VideoV3(saved) if args.v3 else VideoModel(saved)
    ema = deepcopy(video.adapter).eval().requires_grad_(False)
    probe = TurnProbe().cuda().eval().requires_grad_(False)
    probe.load_state_dict(saved["probe"] if args.resume or args.v3 else torch.load(
        ROOT / "checkpoints/turn-probe.pt", map_location="cpu", weights_only=True))
    trainable = [p for p in video.parameters() if p.requires_grad]
    if args.v3:
        # Embed only the parent's inference tensors for matched V2 comparisons.
        parent = saved["parent"] if args.resume else {k: saved[k] for k in
                  ("model_kind", "reference", "step", "ema", "world", "decoder")}
        avg_world = deepcopy(video.world).eval().requires_grad_(False)
        groups = [
            dict(params=[p for n, p in video.adapter.named_parameters() if not n.startswith("camera.")], lr=5e-5),
            dict(params=video.adapter.camera.parameters(), lr=2e-4),
            dict(params=[p for p in video.world.parameters() if p.requires_grad], lr=1e-5),
        ]
        opt = torch.optim.AdamW(groups, fused=True)
    else:
        opt = torch.optim.AdamW(video.adapter.parameters(), lr=1e-4, fused=True)
    start = 0
    if args.resume:
        start = saved["step"]
        video.adapter.load_state_dict(saved["model"])
        if args.v3:
            video.world.load_state_dict(saved["train_world"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    if start >= args.steps:
        raise SystemExit(f"Already at step {start}. Increase --steps to continue.")
    dataset = CS2Windows("train", context=CONTEXT, horizon=HORIZON)
    turns = turning_indices(dataset)
    print(f"{len(turns)} turning windows, {len(dataset)} total. "
          f"{sum(p.numel() for p in trainable):,} trainable parameters", flush=True)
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
        torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), video.adapter.parameters()):
                avg.lerp_(param, max(.01, 1 / step))
            if args.v3:
                for avg, param in zip(avg_world.parameters(), video.world.parameters()):
                    if param.requires_grad:
                        avg.lerp_(param, max(.01, 1 / step))
        if step == start + 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step}  loss {loss.item():.4f}  elapsed {perf_counter()-clock:.1f}s  "
                  f"peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB  "
                  f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
        if step % 500 == 0 or step == args.steps:
            tmp = path.with_name(path.name + ".tmp")
            state = dict(model_kind=kind, reference=True, step=step, probe=probe.state_dict(),
                         model=video.adapter.state_dict(), ema=ema.state_dict(),
                         optimizer=opt.state_dict(), sampler=rng.get_state(),
                         cuda_rng=torch.cuda.get_rng_state())
            if args.v3:
                state.update(parent=parent, world=avg_world.state_dict(), train_world=video.world.state_dict())
            else:
                state.update(world=video.world.state_dict(), decoder=video.decoder.state_dict())
            torch.save(state, tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", action="store_true", help="Fine-tune V2 with camera attention and paired yaw")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    args.base = args.base or ROOT / "checkpoints" / ("video.pt" if args.v3 else "diffusion-ref-extended.pt")
    args.checkpoint = args.checkpoint or ROOT / "checkpoints" / ("video-v3.pt" if args.v3 else "video.pt")
    if args.steps is None:
        args.steps = 5000 if args.v3 else 2000
    if min(args.steps, args.batch_size) < 1:
        parser.error("Steps and batch size must be positive")
    train(args)
