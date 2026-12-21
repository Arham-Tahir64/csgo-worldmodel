"""Matched, graph-captured 4060 screen. No V10 weights in either model."""
import argparse
from copy import deepcopy
import json
from time import perf_counter

import torch
from torch.utils.data import default_collate

from cache_v13 import balanced
from cs2_data import CS2Windows, ROOT, REVISION, VAE_REVISION
from screen import OUT, validation
from video_v20 import ContinuousWorld


def inputs(b):
    return dict(context=b["context"][:, -4:], delta=b["delta"][:, -8:].float(),
                buttons=b["buttons"][:, -8:], weapon=b["weapon"][:, -8:])


def dataset(get_inputs=inputs):
    ds = CS2Windows("train", context=16, horizon=8)
    indices, groups = balanced(ds, 8192)
    tensors = {}
    for start in range(0, len(indices), 256):
        b = default_collate([ds[i] for i in indices[start:start+256].tolist()])
        for key, v in dict(**get_inputs(b), target=b["target"]).items():
            if key not in tensors:
                tensors[key] = torch.empty(len(indices), *v.shape[1:], device="cuda", dtype=v.dtype)
            tensors[key][start:start+len(v)].copy_(v)
    print("Training pool", groups.bincount().tolist(), flush=True)
    return indices, tensors


def checkpoint(arm, seed, version=20):
    return ROOT/f"checkpoints/video-v{version}-{arm}-{seed}.pt"


def diagnostic(model, val):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        errors = [(model(**x)-y).abs().mean((2, 3, 4)) for x, y in val]
    # Compare gradients back to the same history layer on a fixed minibatch.
    x, y = val[0]
    z = model(**x)
    losses = (z-y).abs().mean((0, 2, 3, 4))
    name, weight = ("history_grad", model.history[0].weight)
    if not weight.requires_grad:
        name, weight = "action_grad", model.action[0].weight
    if not weight.requires_grad:
        name, weight = next((k, p) for k, p in model.named_parameters() if p.requires_grad)
        name += "_grad"
    norms = [torch.autograd.grad(loss, weight, retain_graph=True)[0].norm()
             for loss in losses.unbind()]
    return {"latent": torch.cat(errors).mean(0).tolist(), name: torch.stack(norms).tolist()}


def train(arm, args, indices, data, val, *, factory=ContinuousWorld, version=20, parent=None, objective=None):
    path = checkpoint(arm, args.seed, version)
    if path.exists() and not args.resume:
        raise FileExistsError(path)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    net = factory().cuda()
    ema = deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=.0003, fused=True)
    start, curve = 0, []
    if args.resume:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["arm"] == arm and torch.equal(indices, saved["indices"])
        assert saved["revision"] == REVISION and saved["vae"] == VAE_REVISION
        assert saved.get("parent") == parent
        start, curve = saved["step"], saved["curve"]
        net.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
    if start >= args.steps:
        raise ValueError(f"Already at {start}")
    index = torch.zeros(4, dtype=torch.long, device="cuda")
    frame = torch.zeros(1, dtype=torch.long, device="cuda")
    count = sum(p.numel() for p in net.parameters())
    print(arm, count, "parameters", flush=True)
    torch.cuda.reset_peak_memory_stats()

    def backward():
        opt.zero_grad(set_to_none=True)
        b = {k: v.index_select(0, index) for k, v in data.items()}
        target = b.pop("target").float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if objective is None:
                loss = net.objective(b, target, arm == "teacher")
            else:
                loss = objective(net, b, target, frame)
        loss.backward()
        return loss.detach()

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
    elapsed = curve[-1]["seconds"] if curve else 0
    running = torch.zeros((), device="cuda")
    params, avg = list(net.parameters()), list(ema.parameters())
    for step in range(start+1, args.steps+1):
        if objective is not None:
            frame.fill_((step-1) % 8)
        index.copy_(torch.randint(len(indices), (4,), generator=rng))
        graph.replay()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(.005, 1/step))
            running.add_(loss)
        if step % 500 == 0 or step == args.steps:
            stats = diagnostic(ema, val)
            row = dict(step=step, loss=running.item()/(step-last), seconds=elapsed+perf_counter()-clock,
                       reserved=torch.cuda.max_memory_reserved()/2**20,
                       allocated=torch.cuda.max_memory_allocated()/2**20, **stats)
            curve.append(row)
            print(arm, step, "MAE 125 ms / 1 s", round(row["latent"][0], 4), round(row["latent"][-1], 4),
                  round(row["seconds"], 1), "s", row["reserved"], "MiB", flush=True)
            running.zero_()
            last = step
            (OUT/f"v{version}-{arm}-{args.seed}.json").write_text(json.dumps(curve, indent=2, allow_nan=False))
        if step % 2500 == 0 or step == args.steps:
            tmp = path.with_suffix(".pt.tmp")
            torch.save(dict(model_kind=f"video_v{version}", arm=arm, step=step, seed=args.seed, indices=indices,
                            model=net.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                            sampler=rng.get_state(), curve=curve, parameters=count,
                            revision=REVISION, vae=VAE_REVISION, parent=parent), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("direct", "teacher", "both"), default="both")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    indices, data = dataset()
    val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
    for arm in (("direct", "teacher") if args.arm == "both" else (args.arm,)):
        train(arm, args, indices, data, val)
        torch.cuda.empty_cache()
