"""V21. Matched information ablation using native 32 Hz controls, 8 Hz forecasts."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from audit_sampling import sources
from cache_v4 import digest
from cs2_data import CACHE
from evaluate_v20 import evaluate
from screen import OUT, validation
from train_v20 import ContinuousWorld, inputs, train, dataset, checkpoint

ARMS = ("aggregate", "summary", "ordered")


class Controls:
    def __init__(self):
        keys = {x["key"] for x in json.loads((CACHE/"index.json").read_text()) if x["split"] in ("train", "val")}
        self.raw = {}
        for key, kind, a in sources(keys):
            if kind == "actions":
                self.raw[key] = torch.from_numpy(np.column_stack((a["buttons"] & 127, a["delta_yaw"],
                                                                  a["delta_pitch"])).astype(np.float32))
        assert set(self.raw) == keys

    def __call__(self, b):
        x = inputs(b)
        start = b["frame"][:, -9:-1].long()
        assert torch.all(b["frame"][:, -8:].long()-start == 4)
        idx = start[:, :, None]+torch.arange(4)
        raw = torch.stack([self.raw[k][i] for k, i in zip(b["key"], idx)])
        movement = ((raw[..., 0].long().unsqueeze(-1) >> torch.arange(7)) & 1).float()
        assert torch.equal(movement.amax(2), x["buttons"][:, :, :7])
        torch.testing.assert_close(raw[..., 1:].sum(2), x["delta"], rtol=1e-4, atol=1e-4)
        x["buttons"] = torch.cat((x["buttons"], movement.flatten(2), raw[..., 1:].flatten(2)), -1)
        return x


class TimedWorld(ContinuousWorld):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.timing = nn.Linear(36, 352, bias=False)
        nn.init.zeros_(self.timing.weight)

    def controls(self, delta, buttons, weapon):
        base = super().controls(delta, buttons[:, :, :12], weapon)
        m = buttons[:, :, 12:40].unflatten(-1, (4, 7))
        d = buttons[:, :, 40:].unflatten(-1, (4, 2))
        combined = buttons[:, :, :7]
        if self.arm == "aggregate":
            m = combined.unsqueeze(2).expand_as(m)
            d = delta.unsqueeze(2).expand_as(d)/4
        elif self.arm == "summary":
            m = torch.stack((m[:, :, 0], m.mean(2), m[:, :, -1], combined), 2)
            d = torch.stack((d[:, :, 0], d.mean(2), d[:, :, -1], d.abs().mean(2)), 2)
        elif self.arm != "ordered":
            raise ValueError(self.arm)
        features = torch.cat((m.flatten(2), (4*d/self.scale).asinh().flatten(2)), -1)
        return base+self.timing(features)


def strata(get_inputs, name):
    flags = {}
    for b in validation():
        x = get_inputs(b)
        m = x["buttons"][:, :, 12:40].unflatten(-1, (4, 7))
        changed = (m != m[:, :, :1]).any(-1).any(-1)
        ambiguous = (m != m.amax(2, keepdim=True)).any(-1).all(-1)
        for j, i in enumerate(b["index"].tolist()):
            flags[i] = torch.stack((changed[j], ambiguous[j]))
    rows = json.loads((OUT/(name+".json")).read_text())["rows"]
    affected, impossible = torch.stack([flags[r["index"]] for r in rows]).numpy().transpose(1, 0, 2)
    report = {}
    for group, mask in (("changed", affected), ("stable", ~affected), ("ambiguous", impossible)):
        report[group] = dict(edges=int(mask.sum()), windows=int(mask.any(1).sum()),
                             **{k: float(np.array([r[k]["mae"] for r in rows])[mask].mean()) for k in ARMS})
    print(report, flush=True)
    (OUT/(name+"-strata.json")).write_text(json.dumps(report, indent=2, allow_nan=False))


def run(args):
    control = Controls()
    if not args.evaluate:
        ids, data = dataset(control)
        val = [({k: v.cuda() for k, v in control(b).items()}, b["target"].cuda().float()) for b in validation()]
        for arm in ARMS:
            train(arm, args, ids, data, val, version=21, factory=lambda: TimedWorld(arm))
            torch.cuda.empty_cache()
        del data, val
    models, provenance = {}, {}
    for arm in ARMS:
        path = checkpoint(arm, args.seed, 21)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["arm"] == arm and saved["step"] == args.steps
        models[arm] = TimedWorld(arm).cuda().eval()
        models[arm].load_state_dict(saved["ema"])
        provenance[arm] = dict(step=saved["step"], seed=args.seed, sha=digest(path))
    name = f"v21-{args.seed}-{args.steps}"
    evaluate(models, provenance, name, control, timed=True)
    strata(control, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    run(parser.parse_args())
