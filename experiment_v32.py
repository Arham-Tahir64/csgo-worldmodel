"""Matched geometry screens with V31 as frozen starting point."""
import argparse
import json

import torch
from torch.nn import functional as F

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from experiment_v25 import build
from experiment_v27 import score_motion
from motion_v27 import sequence_loss
from screen import OUT, measure, validation
from test_dreamer_detail import load_vae
from train_v20 import train, dataset, inputs, checkpoint
from turn_probe import TurnProbe
from video_v32 import initialize, spatial_loss

BASE = checkpoint("steady", 27, 31)


def objective(net, x, y, frame):
    pred, state, initial = net.rollout(**x)
    return (net.forecast_loss(x, y, False, pred, state, initial)
            +sequence_loss(pred, y, x["context"][:, -1:].float())+.5*spatial_loss(pred, y))


def geometry_scorer():
    motion = score_motion()

    def score(p, t):
        def layout(x):
            # A decoded, coarse image gradient proxy for boundary position and contrast.
            y = F.avg_pool2d(x.flatten(0, 1).mean(1, keepdim=True), 16)
            return torch.cat([y.diff(dim=d).flatten(1) for d in (-1, -2)], 1)
        a, b = layout(p), layout(t)
        alignment = F.cosine_similarity(a, b, dim=1).reshape(len(p), -1)
        return dict(**motion(p, t), structure=alignment, layout_error=(a-b).abs().mean(1).reshape(len(p), -1)*255)
    return score


def summarize(tag, names):
    rows = json.loads((OUT/(tag+".json")).read_text())["rows"]
    long = [r for r in rows if r["distance"] >= 100]
    for name in names:
        def mean(k, subset=rows):
            return torch.tensor([r[name][k] for r in subset]).float().mean(0)
        scores = dict(late=mean("structure")[4:].mean(), long=mean("structure", long)[4:].mean(),
                      layout_mae=mean("layout_error")[4:].mean(), signed=mean("internal"),
                      clip5352=next(r[name]["change"] for r in rows if r["index"] == 5352))
        print(name, {k: round(float(v), 5) for k, v in scores.items()}, flush=True)


@torch.no_grad()
def evaluate(args, parent, arms, version, factory):
    tag = f"v{version}-{args.seed}-{args.steps}"
    models = {"V31": build(parent).cuda().eval()}
    hashes = {"V31": digest(BASE)}
    for arm in arms:
        path = checkpoint(arm, args.seed, version)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["parent"] == hashes["V31"] and saved["step"] == args.steps and saved["arm"] == arm
        models[arm] = factory(saved, arm).cuda().eval()
        hashes[arm] = digest(path)
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["probe"])
    direction = turns(probe, models, inputs)
    print(direction, flush=True)
    (OUT/(tag+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=hashes), indent=2))

    def batches():
        for b in validation():
            x = {k: v.cuda() for k, v in inputs(b).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = {name: net(**x) for name, net in models.items()}
                late = dict(x, delta=x["delta"].clone())
                late["delta"][:, 4:, 0] += 35
                for name, net in models.items():
                    alt = net(**late)
                    torch.testing.assert_close(alt[:, :4], predictions[name][:, :4], atol=0, rtol=0)
                    assert not torch.equal(alt[:, 4:], predictions[name][:, 4:])
            yield b, predictions
    measure(load_vae(), batches(), tag, extra=geometry_scorer())
    summarize(tag, models)


def run(version, arms, factory, loss, *, make_loss=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--arm", choices=arms)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    parent = torch.load(BASE, map_location="cpu", weights_only=True)
    assert parent["arm"] == "steady" and parent["step"] == 5000
    names = [args.arm] if args.arm else arms
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(ids, parent["indices"])
        val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
        for arm in names:
            criterion = make_loss(arm) if make_loss else loss
            train(arm, args, ids, data, val, version=version, factory=lambda: factory(parent, arm),
                  parent=digest(BASE), objective=criterion)
            del criterion
            torch.cuda.empty_cache()
        del data, val
    evaluate(args, parent, names, version, factory)


if __name__ == "__main__":
    run(32, ("instant", "prefix"), initialize, objective)
