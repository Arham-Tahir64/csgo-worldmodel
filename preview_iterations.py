"""Inspect a held-out trajectory. Inference uses only observations and controls."""
import argparse

import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cs2_data import ROOT
from screen import OUT, panel
from test_dreamer_detail import draw_grid, load_vae
from train_v20 import inputs, checkpoint, ContinuousWorld
from video_v3 import evaluation_window, video_comparison
from video_v22 import Renderer


@torch.inference_mode()
def preview(index, seed, followup=False):
    ds, ids = panel()
    if index not in ids:
        raise ValueError(f"Select one of the screen indices {ids}")
    old = torch.load(ROOT/"checkpoints/video-v10.pt", weights_only=True, map_location="cpu")
    baseline = video_comparison(old)[0]
    batch = default_collate([evaluation_window(ds, index, old)])
    past = {k: batch[k] for k in ("context", "buttons", "delta", "weapon")}
    x = {k: v.cuda() for k, v in inputs(past).items()}
    path = checkpoint("direct", 20)
    world = ContinuousWorld().cuda().eval()
    world.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["ema"])
    if followup:
        variants = {}
        for arm in ("plain", "distribution"):
            saved = torch.load(checkpoint(arm, 25, 25), weights_only=True, map_location="cpu")
            assert saved["parent"] == digest(path)
            variants[arm] = ContinuousWorld().cuda().eval()
            variants[arm].load_state_dict(saved["ema"])
    else:
        renderer = Renderer(True).cuda().eval()
        saved = torch.load(checkpoint("diffusion", 20, 22), weights_only=True, map_location="cpu")
        assert saved["parent"] == digest(path)
        renderer.load_state_dict(saved["ema"])
    gen = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn(8, 4, 16, 28, device="cuda", generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = baseline.sample(past, noise, .75).reshape_as(noise)
        if followup:
            direct = world(**x)[0]
            left, right = [net(**x)[0] for net in variants.values()]
            titles = ["V25 plain", "V25 distribution"]
        else:
            prepared = renderer.prepare(world, x)
            direct = prepared[0][0]
            residual = renderer.sample(prepared, noise)[0]
            left, right = direct+.65*residual, direct+residual
            titles = ["V22 65%", "V22 full"]
    target = batch["target"][0].cuda().float()
    rows = [torch.stack([x["context"][0, -1].float(), original[t], direct[t],
                         left[t], right[t], target[t]]) for t in (0, 1, 3, 7)]
    name = ("v25-" if followup else "")+f"rollout-{index}-{seed}.png"
    draw_grid(load_vae(), rows, ["Observed", "V10", "V20 direct", *titles, "Target"],
              name, [f"Validation {index}   +{ms} ms" for ms in (125, 250, 500, 1000)])
    print(OUT/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=5352)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--v25", action="store_true")
    args = parser.parse_args()
    preview(args.index, args.seed, args.v25)
