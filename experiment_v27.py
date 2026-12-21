"""Motion screens from V25 with matched batches and a frozen appearance encoder and readout."""
import argparse
import json

import torch

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_v20 import turns
from experiment_v25 import build
from motion_v27 import objective
from perception import perceptual_scorer
from screen import OUT, measure, validation
from test_dreamer_detail import load_vae
from train_v20 import train, dataset, inputs, checkpoint
from turn_probe import TurnProbe

BASE = checkpoint("distribution", 25, 25)


def initialize(parent):
    net = build(parent)
    net.encoder.requires_grad_(False)
    net.readout.requires_grad_(False)
    return net


def score_motion():
    perceptual = perceptual_scorer()

    def score(p, t):
        def change(x):
            return x.diff(dim=1).abs().mean((2, 3, 4))*255
        pc, tc = change(p), change(t)
        # Direction after the first prediction, independent of the real anchor.
        def delta(x):
            d = torch.nn.functional.avg_pool2d(x.flatten(0, 1), 8)
            return d.reshape(len(x), 8, -1).diff(dim=1)
        a, b = delta(p), delta(t)
        def signed(a):
            return 2*(a*b).sum((1, 2))/((a.square()+b.square()).sum((1, 2))+1e-6)
        return dict(**perceptual(p, t), per_step=pc, recorded=tc, internal=signed(a),
                    delayed=signed(a.roll(1, 1)), magnitude_error=(pc-tc).abs().mean(1))
    return score


@torch.no_grad()
def evaluate(args, parent, arms, version, base):
    tag = f"v{version}-{args.seed}-{args.steps}"
    models, info = {"V25": build(torch.load(BASE, weights_only=True, map_location="cpu")).cuda().eval()}, {}
    if base != BASE:
        models[parent["model_kind"][6:].upper()] = build(parent).cuda().eval()
    for arm in arms:
        path = checkpoint(arm, args.seed, version)
        s = torch.load(path, weights_only=True, map_location="cpu")
        assert s["parent"] == digest(base) and s["step"] == args.steps and s["arm"] == arm
        models[arm] = build(s).cuda().eval()
        info[arm] = dict(hash=digest(path), parent=s["parent"], parameters=s["parameters"])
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

    measure(load_vae(), batches(), tag, extra=score_motion())
    rows = json.loads((OUT/(tag+".json")).read_text())["rows"]
    for name in models:
        scores = [r[name] for r in rows]
        clip = next(r[name] for r in rows if r["index"] == 5352)
        print(name, {k: round(sum(r[k] for r in scores)/len(scores), 4)
                     for k in ("internal", "delayed", "magnitude_error")},
              "change on 5352", round(clip["change"], 3), "vs", round(sum(clip["recorded"])/7, 3),
              "last pair", round(clip["per_step"][-1], 3), flush=True)


def run(version, objectives, *, training_loss=None, base=BASE, factory=initialize):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--arm", choices=tuple(objectives))
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    parent = torch.load(base, weights_only=True, map_location="cpu")
    assert parent["step"] == 5000
    if base == BASE:
        assert parent["arm"] == "distribution"
    else:
        assert parent["parent"] == digest(BASE)
    arms = [args.arm] if args.arm else list(objectives)
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(parent["indices"], ids)
        val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
        for arm in arms:
            loss = training_loss() if training_loss is not None else objectives[arm]
            train(arm, args, ids, data, val, version=version, factory=lambda: factory(parent),
                  parent=digest(base), objective=loss)
            del loss
            torch.cuda.empty_cache()
        del data, val
    evaluate(args, parent, arms, version, base)


if __name__ == "__main__":
    run(27, {"control": None, "motion": objective})
