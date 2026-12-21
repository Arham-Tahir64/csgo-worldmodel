"""V25. Train V20 on local distributions of decoded visual features, with a matched continuation."""
import argparse
import json

import torch
from torch.nn import functional as F

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from experiment_v24 import BASE
from perception import perceptual_scorer
from screen import OUT, measure, validation
from test_dreamer_detail import load_vae
from train_v4 import Perceptual
from train_v20 import ContinuousWorld, checkpoint, train, dataset, inputs
from turn_probe import TurnProbe

ARMS = ("plain", "distribution")


def ordered_features(features):
    """Sort each channel inside four quadrants. Preserve regional appearance statistics."""
    b, c, h, w = features.shape
    tiles = features.reshape(b, c, 2, h//2, 2, w//2).transpose(3, 4).flatten(4)
    return tiles.sort(dim=-1).values


class Appearance(Perceptual):
    def describe(self, z):
        rgb = self.vae.decode(z/self.vae.config.scaling_factor).sample.float()
        x = ((rgb*.5+.5).clamp(0, 1)-self.mean)/self.std
        values = []
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in (4, 5):
                values.append(ordered_features(x.float()))
        return values

    def objective(self, net, b, target, frame):
        pred, state, initial = net.rollout(**b)
        loss = net.forecast_loss(b, target, False, pred, state, initial)
        # One forecast from the first random window per update. Cycle over all horizons.
        with torch.no_grad():
            real = self.describe(target[0].index_select(0, frame))
        fake = self.describe(pred[0].index_select(0, frame))
        return loss+.35*sum(F.l1_loss(p, y) for p, y in zip(fake, real))


def build(saved):
    net = ContinuousWorld()
    net.load_state_dict(saved["ema"])
    return net


@torch.no_grad()
def evaluate(parent, args, *, version=25, arms=ARMS, loader=None):
    tag = f"v{version}-{args.seed}-{args.steps}"
    models, info = {"V20": build(parent).cuda().eval()}, {}
    for arm in arms:
        path = checkpoint(arm, args.seed, version)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["step"] == args.steps and saved["arm"] == arm and saved["parent"] == digest(BASE)
        models[arm] = (build(saved) if loader is None else loader(arm, saved)).cuda().eval()
        info[arm] = dict(hash=digest(path), parent=saved["parent"], parameters=saved["parameters"])
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["probe"])
    direction = turns(probe, models, inputs)
    print(direction, flush=True)
    (OUT/(tag+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=info), indent=2))

    def batches():
        for b in validation():
            x = {k: v.cuda() for k, v in inputs(b).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = {name: net(**x) for name, net in models.items()}
            yield b, predictions
    measure(load_vae(), batches(), tag, extra=perceptual_scorer())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    parent = torch.load(BASE, weights_only=True, map_location="cpu")
    assert parent["step"] == 25000 and parent["arm"] == "direct"
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(parent["indices"], ids)
        val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
        for arm in ((args.arm,) if args.arm else ARMS):
            objective = Appearance().objective if arm == "distribution" else None
            train(arm, args, ids, data, val, version=25, factory=lambda: build(parent),
                  parent=digest(BASE), objective=objective)
            del objective
            torch.cuda.empty_cache()
        del data, val
    if args.arm is None or args.evaluate:
        evaluate(parent, args)
