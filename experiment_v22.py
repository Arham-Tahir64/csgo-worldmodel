"""Train the V22 renderer pair on a frozen V20. Evaluate full samples, including reversal."""
import argparse
from copy import deepcopy
import json
from time import perf_counter

import torch

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from screen import OUT, measure, validation
from test_dreamer_detail import load_vae
from train_v20 import checkpoint, dataset, inputs, ContinuousWorld
from turn_probe import TurnProbe
from video_v22 import Renderer


BASE = checkpoint("direct", 20)


def fit(world, name, args, ids, data, *, version=22):
    path = checkpoint(name, args.seed, version)
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    random = torch.Generator(device="cuda").manual_seed(args.seed)
    temporal = (name == "temporal") if version == 23 else None
    model = Renderer(name != "deterministic", temporal=temporal).cuda()
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, fused=True)
    params, avg = list(model.parameters()), list(ema.parameters())
    index = torch.zeros(4, device="cuda", dtype=torch.long)
    noise = torch.zeros(32, 4, 16, 28, device="cuda")
    sigma = torch.ones(32, 1, 1, 1, device="cuda")
    torch.cuda.reset_peak_memory_stats()

    def backward():
        opt.zero_grad(set_to_none=True)
        b = {k: v.index_select(0, index) for k, v in data.items()}
        y = b.pop("target").float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prepared = model.prepare(world, b)
            loss = model.objective(prepared, y, noise, sigma)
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
    running = torch.zeros((), device="cuda")
    start, last, curve = perf_counter(), 0, []
    for step in range(1, args.steps+1):
        index.copy_(torch.randint(len(ids), (4,), generator=rng))
        noise.normal_(generator=random)
        if version == 23:
            # All eight samples share the current Euler noise level at inference.
            levels = torch.randn(4, 1, 1, 1, device="cuda", generator=random)
            sigma.copy_((levels*1.2-.8).exp().clamp_(.015, 5.).repeat_interleave(8, 0))
        else:
            sigma.normal_(-.8, 1.2, generator=random).exp_().clamp_(.015, 5.)
        graph.replay()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(.005, 1/step))
            running.add_(loss)
        if step % 1000 == 0 or step == args.steps:
            row = dict(step=step, loss=running.item()/(step-last), seconds=perf_counter()-start,
                       reserved=torch.cuda.max_memory_reserved()/2**20)
            print(name, row, flush=True)
            curve.append(row)
            running.zero_()
            last = step
    torch.save(dict(model_kind=f"video_v{version}", arm=name, seed=args.seed, parent=digest(BASE),
                    step=args.steps, ema=ema.state_dict(), indices=ids, curve=curve), path)


def reader(world, model, strength):
    # Each pair of opposite-control calls gets identical starting noise.
    gen = torch.Generator(device="cuda").manual_seed(17)
    pending = None
    def sample(**x):
        nonlocal pending
        if pending is None:
            noise = pending = torch.randn(len(x["context"])*8, 4, 16, 28, device="cuda", generator=gen)
        else:
            noise, pending = pending, None
        prepared = model.prepare(world, x)
        return prepared[0]+strength*model.sample(prepared, noise)
    return sample


@torch.no_grad()
def evaluate(world, args):
    models, info = {}, {}
    for name in ("deterministic", "diffusion"):
        path = checkpoint(name, args.seed, 22)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["parent"] == digest(BASE) and saved["step"] == args.steps and saved["arm"] == name
        net = Renderer(name == "diffusion").cuda().eval()
        net.load_state_dict(saved["ema"])
        models[name] = net
        info[name] = dict(sha=digest(path), curve=saved["curve"])
    det, edm = models.values()
    tag = f"v22-{args.seed}-{args.steps}"
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["probe"])

    candidates = {"V20": world, "det": reader(world, det, 1.), "edm65": reader(world, edm, .65), "edm": reader(world, edm, 1.)}
    direction = turns(probe, candidates, inputs)
    print(direction, flush=True)
    (OUT/(tag+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=info), indent=2))

    def batches():
        generators = [torch.Generator(device="cuda").manual_seed(s) for s in (17, 42)]
        for b in validation():
            x = {k: v.cuda() for k, v in inputs(b).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prepared = det.prepare(world, x)
                base = prepared[0]
                noise = [torch.randn(base.flatten(0, 1).shape, device='cuda', generator=g) for g in generators]
                direct = base+det.sample(prepared, noise[0])
                a, c = [edm.sample(prepared, z) for z in noise]
            yield b, {"V20": base, "det": direct, "edm65 seed 17": base+.65*a, "edm seed 17": base+a,
                      "edm65 seed 42": base+.65*c, "edm seed 42": base+c}
    measure(load_vae(), batches(), tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    assert saved["step"] == 25000 and saved["arm"] == "direct"
    world = ContinuousWorld().cuda().eval().requires_grad_(False)
    world.load_state_dict(saved["ema"])
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(saved["indices"], ids)
        for name in ("deterministic", "diffusion"):
            fit(world, name, args, ids, data)
            torch.cuda.empty_cache()
        del data
    evaluate(world, args)
