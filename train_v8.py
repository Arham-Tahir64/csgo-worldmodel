"""Train the joint motion denoiser against fresh noise and cached Dreamer states."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from cache_v4 import CACHE, digest
from cache_v11 import PAIRS
from cs2_data import ROOT
from video_v8 import DENOISERS
from video_v11 import POST_FILTERS
from cache_layout import LAYOUT


def train(args):
    path = args.checkpoint
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or choose a different path.")
    torch.manual_seed(83)
    rng = torch.Generator().manual_seed(83)
    saved = torch.load(path if args.resume else args.base, weights_only=True, map_location="cpu")
    kind = f"video_v{args.version}"
    source = f"video_v{args.source_version}"
    if saved["model_kind"] != (kind if args.resume else source):
        raise ValueError(f"Expected {kind if args.resume else source} checkpoint")
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    if cache["parent_hash"] != saved["parent_hash"] or not torch.equal(cache["indices"], saved["indices"]):
        raise ValueError("Use the original V4 cache for this V7 model")
    if args.version in (9, 10):
        cache_layout = torch.load(args.layout, map_location="cpu", weights_only=True, mmap=True)
        if (cache_layout["parent_hash"] != saved["parent_hash"]
                or not torch.equal(cache_layout["indices"], saved["indices"])):
            raise ValueError("Layout cache mismatch")
        layouts, levels = cache_layout["layouts"].cuda(), cache_layout["sigma"].cuda()
    if kind in POST_FILTERS:
        v10 = saved["v10"] if args.resume else {k: saved[k] for k in ("model_kind", "step", "v7", "ema")}
        sha = saved["v10_hash"] if args.resume else digest(args.base)
        parent = dict(v10=v10, v10_hash=sha)
        pairs = torch.load(args.pairs, map_location="cpu", weights_only=True, mmap=True)
        if sha != pairs["sha"] or not torch.equal(pairs["indices"], saved["indices"]):
            raise ValueError("V10 forecast cache mismatch")
        data = {k: x.cuda() for k, x in pairs["tensors"].items()}
        data.update(context=cache["tensors"]["context"].cuda(),
                    delta=cache["tensors"]["delta"].cuda(), target=cache["tensors"]["target"].cuda())
        net = POST_FILTERS[kind]().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, fused=True)
    else:
        v7 = saved["v7"] if args.resume or args.version == 10 else {
            k: saved[k] for k in ("model_kind", "step", "v4", "ema")}
        parent = dict(v7=v7)
        data = {k: v.cuda() for k, v in cache["tensors"].items() if k != "residual"}
        net = DENOISERS[kind]().cuda()
        weights = v7["v4"]["ema"]
        net.memory.load_state_dict({k: weights[k] for k in net.memory.state_dict()})
        if args.version == 10 and not args.resume:
            net.load_state_dict(saved["ema"])
        scale = .25 if args.version == 10 else 1.
        opt = torch.optim.AdamW([
            dict(params=net.memory.parameters(), lr=3e-5 * scale),
            dict(params=[p for n, p in net.named_parameters() if not n.startswith("memory.")], lr=2e-4 * scale)
        ], fused=True)
    avg = deepcopy(net).eval().requires_grad_(False)
    start = 0
    if args.resume:
        start = saved["step"]
        opt.load_state_dict(saved["optimizer"])
        net.load_state_dict(saved["model"])
        avg.load_state_dict(saved["ema"])
        rng.set_state(saved["sampler"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    if start >= args.steps:
        raise SystemExit(f"Already at {start} steps")
    path.parent.mkdir(parents=True, exist_ok=True)
    params, ema = list(net.parameters()), list(avg.parameters())
    print(f"{sum(p.numel() for p in params):,} trainable parameters, batch {args.batch_size}", flush=True)
    running = torch.zeros((), device="cuda")
    clock, last = perf_counter(), start
    for step in range(start+1, args.steps+1):
        idx = torch.randint(len(cache["indices"]), (args.batch_size,), generator=rng).cuda()
        batch = {k: v.index_select(0, idx) for k, v in data.items()}
        if args.version in (9, 10):
            level = torch.randint(len(levels), (args.batch_size,), device="cuda")
            batch.update(layout=layouts[idx, level], sigma=levels[level])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net.objective(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(.005, 1/step))
            running.add_(loss.detach())
        if step == start+1 or step % 500 == 0 or step == args.steps:
            print(f"step {step} mean loss {running.item()/(step-last):.5f} elapsed {perf_counter()-clock:.1f}s "
                  f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
            running.zero_()
            last = step
        if step % 1000 == 0 or step == args.steps:
            tmp = path.with_name(path.name+".tmp")
            torch.save(dict(model_kind=kind, step=step, **parent, probe=saved["probe"],
                            parent_hash=saved["parent_hash"], indices=cache["indices"],
                            model=net.state_dict(), ema=avg.state_dict(), optimizer=opt.state_dict(),
                            sampler=rng.get_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v9", action="store_const", const=9, dest="version", help="Train layout corrections")
    versions.add_argument("--v10", action="store_const", const=10, dest="version", help="Train temporal layout changes")
    versions.add_argument("--v11", action="store_const", const=11, dest="version", help="Learn temporal reuse during motion")
    versions.add_argument("--v12", action="store_const", const=12, dest="version", help="Retrieve observed detail for V10")
    parser.set_defaults(version=8)
    parser.add_argument("--layout", type=Path, default=LAYOUT)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.source_version = {10: 9, 11: 10, 12: 10}.get(args.version, 7)
    args.base = args.base or ROOT / f"checkpoints/video-v{args.source_version}.pt"
    args.checkpoint = args.checkpoint or ROOT / f"checkpoints/video-v{args.version}.pt"
    if min(args.batch_size, args.steps) < 1:
        parser.error("Steps and batch size must be positive")
    train(args)
