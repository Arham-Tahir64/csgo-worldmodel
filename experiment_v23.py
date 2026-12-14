"""Matched causal temporal diffusion versus frame-local control, with shared clip noise levels."""
import argparse
import json

import torch

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from experiment_v22 import fit, BASE
from screen import OUT, validation, measure
from test_dreamer_detail import load_vae
from train_v20 import ContinuousWorld, inputs, checkpoint, dataset
from turn_probe import TurnProbe
from video_v22 import Renderer

ARMS = ("local", "temporal")


@torch.no_grad()
def evaluate(world, args):
    from perception import perceptual_scorer
    nets, metadata = {}, {}
    for name in ARMS:
        path = checkpoint(name, args.seed, 23)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["parent"] == digest(BASE) and saved["step"] == args.steps and saved["arm"] == name
        model = Renderer(True, temporal=name == "temporal").cuda().eval()
        model.load_state_dict(saved["ema"])
        nets[name] = model
        metadata[name] = dict(sha=digest(path), curve=saved["curve"])
    tag = f"v23-{args.seed}-{args.steps}"
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["probe"])
    from experiment_v22 import reader
    direction = turns(probe, {name: reader(world, net, 1.) for name, net in nets.items()}, inputs)
    (OUT/(tag+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=metadata), indent=2))
    print(direction, flush=True)

    def batches():
        generators = [torch.Generator(device="cuda").manual_seed(s) for s in (17, 42)]
        for b in validation():
            x = {k: v.cuda() for k, v in inputs(b).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prepared = Renderer.prepare(world, x)
                base = prepared[0]
                noise = [torch.randn(base.flatten(0, 1).shape, device="cuda", generator=g) for g in generators]
                forecasts = {"V20": base}
                for name, net in nets.items():
                    for seed, z in zip((17, 42), noise):
                        forecasts[f"{name} {seed}"] = base+net.sample(prepared, z)
            yield b, forecasts
    measure(load_vae(), batches(), tag, extra=perceptual_scorer())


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
        for name in ARMS:
            fit(world, name, args, ids, data, version=23)
            torch.cuda.empty_cache()
        del data
    evaluate(world, args)
