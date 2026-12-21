"""Fine-tune camera-aware recurrent attention with observed versus evolving memory."""
import argparse
import json

import torch

from cache_v4 import digest
from experiment_v24 import BASE
from experiment_v25 import evaluate
from screen import OUT, validation
from train_v20 import train, dataset, inputs
from video_v26 import SceneMemory

ARMS = ("evolving", "observed")


def load(arm, saved):
    model = SceneMemory(arm == "observed")
    if saved["model_kind"] == "video_v20":
        weights = model.state_dict()
        weights.update(saved["ema"])
        model.load_state_dict(weights)
    else:
        model.load_state_dict(saved["ema"])
    return model


def strata(args):
    tag = f"v26-{args.seed}-{args.steps}"
    rows = json.loads((OUT/(tag+".json")).read_text())["rows"]
    yaw = {}
    for b in validation():
        turn = b["delta"][:, -8:, 0].cumsum(1).abs().amax(1)
        yaw.update(zip(b["index"].tolist(), turn.tolist()))
    scores = {}
    for label, large in (("turn", True), ("other", False)):
        group = [r for r in rows if (yaw[r["index"]] >= 30) == large]
        scores[label] = dict(count=len(group))
        for key in ("V20", *ARMS):
            scores[label][key] = {metric: sum(r[key][metric][-1] for r in group)/len(group)
                                  for metric in ("mae", "align")}
    print(scores)
    (OUT/(tag+"-strata.json")).write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    parent = torch.load(BASE, weights_only=True, map_location="cpu")
    assert parent["step"] == 25000 and parent["arm"] == "direct"
    if not args.evaluate:
        ids, data = dataset()
        assert torch.equal(parent["indices"], ids)
        val = [({k: v.cuda() for k, v in inputs(b).items()}, b["target"].cuda().float()) for b in validation()]
        for arm in ARMS:
            train(arm, args, ids, data, val, factory=lambda: load(arm, parent), version=26, parent=digest(BASE))
            torch.cuda.empty_cache()
        del data, val
    evaluate(parent, args, version=26, arms=ARMS, loader=load)
    strata(args)
