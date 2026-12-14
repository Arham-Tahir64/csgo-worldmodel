"""Does supervising a predicted coarse layout improve V20 dynamics?"""
import argparse
import json

import torch
from torch import nn
from torch.nn import functional as F

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from layout_diagnostic import centered, coarse
from perception import perceptual_scorer
from screen import measure, OUT, validation
from test_dreamer_detail import load_vae
from train_v20 import ContinuousWorld, checkpoint, train, dataset, inputs
from turn_probe import TurnProbe

BASE = checkpoint("direct", 20)
ARMS = ("free", "layout")


class LayoutWorld(ContinuousWorld):
    def __init__(self, supervise):
        super().__init__()
        self.supervise = supervise
        self.compress = nn.Sequential(nn.Conv2d(128, 64, 1), nn.SiLU(), nn.AvgPool2d(4))
        self.plan = nn.Sequential(nn.Conv2d(64, 96, 3, padding=1), nn.GroupNorm(4, 96), nn.SiLU(),
                                  nn.Conv2d(96, 4, 3, padding=1))
        self.mean = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))
        self.condition = nn.Sequential(nn.Conv2d(4, 64, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(64, 32*16, 1), nn.PixelShuffle(4), nn.Conv2d(32, 192, 1))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def transition(self, x):
        baseline, _ = super().transition(x)
        small = self.compress(x)
        common = self.mean(small.float().mean((-2, -1)))
        layout = centered(self.plan(small).float())+common[:, :, None, None]
        return baseline+self.condition(layout), layout

    def objective(self, inputs, target, supervise=False):
        pred, state, initial, layout = self.rollout(**inputs, return_layout=True)
        loss = self.forecast_loss(inputs, target, False, pred, state, initial)
        if self.supervise:
            error = layout-coarse(target)
            loss = loss+.3*(centered(error).abs().mean()+error.mean((-2, -1)).abs().mean())
        return loss


def build(name, saved):
    net = LayoutWorld(name == "layout")
    weights = net.state_dict()
    weights.update(saved["ema"])
    net.load_state_dict(weights)
    return net


@torch.no_grad()
def evaluate(world, args):
    tag = f"v24-{args.seed}-{args.steps}"
    models, metadata = {"V20": world}, {}
    for arm in ARMS:
        path = checkpoint(arm, args.seed, 24)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["step"] == args.steps and saved["arm"] == arm and saved["parent"] == digest(BASE)
        net = LayoutWorld(arm == "layout").cuda().eval()
        net.load_state_dict(saved["ema"])
        models[arm] = net
        metadata[arm] = dict(hash=digest(path), parent=saved["parent"], parameters=saved["parameters"])
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["probe"])
    direction = turns(probe, models, inputs)
    print(direction, flush=True)
    errors = {name: [] for name in models}

    def batches():
        for b in validation():
            x = {k: v.cuda() for k, v in inputs(b).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = {name: net(**x) for name, net in models.items()}
            # Measure the actual output layout, not an auxiliary head's own training loss.
            for name, z in predictions.items():
                err = coarse(z[:, -1:]-b["target"][:, -1:].cuda().float())
                errors[name].append(torch.stack([err.mean((-2, -1)).abs().mean((1, 2)),
                                                 centered(err).abs().mean((1, 2, 3, 4))], 1))
            yield b, predictions
    measure(load_vae(), batches(), tag, extra=perceptual_scorer())
    layout = {k: torch.cat(v).mean(0).tolist() for k, v in errors.items()}
    print("Channel mean and spatial MAE", layout)
    (OUT/(tag+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=metadata,
                                                           layout=layout), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    assert saved["step"] == 25000 and saved["arm"] == "direct"
    world = ContinuousWorld().cuda().eval()
    world.load_state_dict(saved["ema"])
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(saved["indices"], ids)
        val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for arm in ARMS:
                torch.testing.assert_close(build(arm, saved).cuda()(**val[0][0]), world(**val[0][0]))
        for arm in ARMS:
            train(arm, args, ids, data, val, version=24, factory=lambda: build(arm, saved), parent=digest(BASE))
            torch.cuda.empty_cache()
        del data, val
    evaluate(world, args)
