"""Train recurrent dynamics from cached, balanced, open-loop V10 inputs."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cache_v13 import BASE, ROLLOUTS
from cache_v17 import BASE as V15, PAIRS
from cs2_data import CS2Windows, ROOT
from video_v4 import HISTORY, HORIZON
from video_v13 import DYNAMICS, FilterBlend, RecurrentVideo
from video_v18 import DetailEDM


def train(args):
    path = args.checkpoint
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or choose a different checkpoint")
    torch.manual_seed(131)
    rng = torch.Generator().manual_seed(131)
    saved = torch.load(path if args.resume else args.base, map_location="cpu", weights_only=True)
    blend = args.version in (17, 18)
    detail = args.version == 18
    source_kind = "video_v15" if blend else "video_v10"
    if saved["model_kind"] != (args.kind if args.resume else source_kind):
        raise ValueError("Unexpected checkpoint version")
    sha = saved["v10_hash"] if args.resume or blend else digest(args.base)
    extra_state = {}
    if blend:
        extra_state = dict(v15_hash=saved["v15_hash"] if args.resume else digest(args.base),
                           v15_ema=saved["v15_ema"] if args.resume else saved["ema"])
    cache = torch.load(args.cache, mmap=True, map_location="cpu", weights_only=True)
    if cache["sha"] != extra_state.get("v15_hash", sha) or (args.resume and not torch.equal(saved["indices"], cache["indices"])):
        raise ValueError("Mismatched forecast cache or training indices")
    parent = saved["v10"] if args.resume or blend else {k: saved[k] for k in ("model_kind", "step", "v7", "ema")}
    data = {k: x.cuda() for k, x in cache["tensors"].items()}
    net = (DetailEDM() if detail else FilterBlend() if blend else DYNAMICS[args.kind]()).cuda()
    if detail:
        noise_rng = torch.Generator(device="cuda").manual_seed(181)
        if args.resume:
            noise_rng.set_state(saved["noise_rng"])
        eps = torch.zeros(args.batch_size*HORIZON, 4, 16, 28, device="cuda")
        level = torch.ones(len(eps), 1, 1, 1, device="cuda")
    coupled = args.version == 16
    if coupled:
        source = saved if args.resume else torch.load(args.init, map_location="cpu", weights_only=True)
        if (source["v10_hash"] != sha or not torch.equal(source["indices"], cache["indices"])
                or (not args.resume and source["model_kind"] != "video_v14")):
            raise ValueError("Expected V14 initialization with the same V10 and cache")
        net.load_state_dict(source["ema"])
        sampler = RecurrentVideo(source).eval().requires_grad_(False)
        sampler.dynamics = net
        ds = CS2Windows("train", context=HISTORY, horizon=HORIZON)
        noise_rng = torch.Generator(device="cuda").manual_seed(163)
        if args.resume:
            noise_rng.set_state(saved["noise_rng"])
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-5 if coupled else 2e-4, fused=True)
    start = 0
    if args.resume:
        start = saved["step"]
        opt.load_state_dict(saved["optimizer"])
        net.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        rng.set_state(saved["sampler"])
    if start >= args.steps:
        raise SystemExit(f"Already at {start} steps")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, batch {args.batch_size}, "
          f"{len(cache['indices'])} windows", flush=True)
    index = torch.zeros(args.batch_size, device="cuda", dtype=torch.long)

    def backward():
        opt.zero_grad(set_to_none=True)
        b = {k: x.index_select(0, index).float() for k, x in data.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if detail:
                loss = net.objective(b, eps, level)
            else:
                pred = net(**{k: x for k, x in b.items() if k != "target"})
                loss = net.objective(pred, b)
        loss.backward()
        return loss.detach()

    running = torch.zeros((), device="cuda")
    params, avg = list(net.parameters()), list(ema.parameters())
    graph = None
    if not args.eager:
        # Warm-up and capture only gradients. No optimizer steps or sampler advances.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            loss = backward()
    clock, last = perf_counter(), start
    for step in range(start+1, args.steps+1):
        ids = torch.randint(len(cache["indices"]), (args.batch_size,), generator=rng)
        index.copy_(ids)
        if detail:
            eps.normal_(generator=noise_rng)
            level.normal_(-.8, 1.2, generator=noise_rng).exp_().clamp_(.002, 5.)
        if graph is None:
            loss = backward()
        else:
            graph.replay()
        if coupled and step % 8 == 0:
            # Accumulate onto this step's recurrent gradient before clipping.
            batch = default_collate([ds[i] for i in cache["indices"][ids].tolist()])
            noise = torch.randn(args.batch_size*HORIZON, 4, 16, 28, device="cuda", generator=noise_rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                extra = 6*sampler.first_step_loss(batch, noise)
            extra.backward()
            if step == (start//8+1)*8:
                assert not any(p.grad is not None for p in sampler.parent.parameters())
                print(f"First diffusion loss {extra.item()/6:.5f}", flush=True)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(.005, 1/step))
            running.add_(loss)
        if step == start+1 or step % 1000 == 0 or step == args.steps:
            print(f"step {step} mean loss {running.item()/(step-last):.5f} elapsed {perf_counter()-clock:.1f}s "
                  f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
            running.zero_()
            last = step
        if step % 2500 == 0 or step == args.steps:
            tmp = path.with_suffix(".pt.tmp")
            torch.save(dict(model_kind=args.kind, step=step, v10=parent, v10_hash=sha, probe=saved["probe"],
                            indices=cache["indices"], model=net.state_dict(), ema=ema.state_dict(),
                            optimizer=opt.state_dict(), sampler=rng.get_state(),
                            noise_rng=noise_rng.get_state() if coupled or detail else None, **extra_state), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--init", type=Path, default=ROOT / "checkpoints/video-v14.pt")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--version", type=int, default=13, choices=range(13, 19))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
    args = parser.parse_args()
    if min(args.batch_size, args.steps) < 1:
        parser.error("Batch size and steps must be positive")
    args.kind = f"video_v{args.version}"
    args.base = args.base or (V15 if args.version >= 17 else BASE)
    args.cache = args.cache or (PAIRS if args.version >= 17 else ROLLOUTS)
    args.checkpoint = args.checkpoint or ROOT / f"checkpoints/video-v{args.version}.pt"
    train(args)
