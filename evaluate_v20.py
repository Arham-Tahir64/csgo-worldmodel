"""Evaluate deterministic open-loop models on the historical validation panels."""
import argparse
import json

import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cs2_data import ROOT
from evaluate_turns import scores
from screen import OUT, validation, panel, measure
from test_dreamer_detail import load_vae
from train_v20 import ContinuousWorld, inputs, checkpoint
from turn_probe import TurnProbe
from video_v3 import video_comparison


def load_models(seed):
    models, provenance = {}, {}
    for arm in ("direct", "teacher"):
        path = checkpoint(arm, seed)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["arm"] == arm and saved["model_kind"] == "video_v20"
        net = ContinuousWorld().cuda().eval()
        net.load_state_dict(saved["ema"])
        models[arm] = net
        provenance[arm] = dict(step=saved["step"], seed=seed, sha=digest(path))
    return models, provenance


@torch.no_grad()
def turns(probe, models, get_inputs, timed=False):
    ds, ids = panel(256, 8)
    results = {name: [] for name in models}
    for part in range(0, len(ids), 8):
        b = default_collate([ds[i] for i in ids[part:part+8]])
        x = {k: v.cuda() for k, v in get_inputs(b).items()}
        last = x["context"][:, -1:].float()

        def read(frames):
            pairs = torch.cat((last, frames.float()), 1)
            return (probe(pairs)[:, :, 0].argmax(-1)-3).sign()

        real = read(b["target"].cuda())
        reverse = dict(x, delta=x["delta"].clone())
        reverse["delta"][:, :, 0].neg_()
        if timed:
            reverse["buttons"] = x["buttons"].clone()
            reverse["buttons"][:, :, 40::2].neg_()
        for key, net in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, flipped = net(**x), net(**reverse)
            results[key].append(torch.stack([x["delta"][:, :, 0], real, read(pred), read(flipped)], -1))
    return {k: {str(t): scores(*torch.cat(v).flatten(0, 1).T, t) for t in (5, 30)}
            for k, v in results.items()}


@torch.no_grad()
def evaluate(models, provenance, name, get_inputs=inputs, timed=False):
    path = ROOT/"checkpoints/video-v15.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    ref = video_comparison(saved)[0]
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(saved["probe"])
    provenance["v15"] = dict(step=saved["step"], sha=digest(path))
    direction = turns(probe, models, get_inputs, timed)
    print(direction, flush=True)
    (OUT/(name+"-controls.json")).write_text(json.dumps(dict(turns=direction, weights=provenance), indent=2))

    def batches():
        rng = torch.Generator(device="cuda").manual_seed(17)
        noise = torch.cat([torch.randn(4, 8, 4, 16, 28, device="cuda", generator=rng) for _ in range(16)])
        order = {idx: i for i, idx in enumerate(panel()[1])}
        for b in validation():
            full = {k: b[k] for k in ("context", "delta", "buttons", "weapon")}
            x = {k: v.cuda() for k, v in get_inputs(b).items()}
            initial = noise[[order[idx] for idx in b["index"].tolist()]].flatten(0, 1)
            sampled = ref.baseline_v10(full, initial, .75).reshape_as(b["target"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v10 = ref.prepare_sampler(full)[1].reshape_as(b["target"])
                v15 = ref.prepare_sampler(full, ref.recurrent_base)[1].reshape_as(b["target"])
                preds = {key: net(**x) for key, net in models.items()}
            yield b, {"Repeat": x["context"][:, -1:].expand_as(v10), "V10 coarse": v10,
                      "V15 coarse": v15, "V10 final seed 17": sampled, **preds}
    measure(load_vae(), batches(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()
    models, provenance = load_models(args.seed)
    tag = "-".join(str(info["step"]) for info in provenance.values())
    evaluate(models, provenance, f"v20-{args.seed}-{tag}")
