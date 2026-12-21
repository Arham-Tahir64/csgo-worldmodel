"""Independent perceptual and near-static flicker screen. Uses local LPIPS SqueezeNet."""
import json
import sys

import torch

from cache_v4 import digest
from cs2_data import ROOT
from screen import panel, validation, OUT
from test_dreamer_detail import decode, load_vae
from train_v20 import checkpoint, inputs, ContinuousWorld
from video_v3 import video_comparison
from video_v22 import Renderer


def perceptual_scorer():
    sys.path.insert(0, str(ROOT/"metrics/site"))
    import lpips
    torch.hub.set_dir(str(ROOT/"metrics/hub"))
    metric = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).eval().cuda()
    def change(p):
        return p.diff(dim=1).abs().mean(2)*255

    def score(pred, y):
        real = change(y)
        static = real < 3
        values = metric(2*pred.flatten(0, 1)-1, 2*y.flatten(0, 1)-1).reshape(len(y), 8)
        excess = ((change(pred)-real).clamp_min(0)*static).sum((1, 2, 3))/static.sum((1, 2, 3)).clamp_min(1)
        return dict(lpips=values.mean(1), lpips_last=values[:, -1], static_excess=excess)
    return score


@torch.no_grad()
def audit():
    metric = perceptual_scorer()
    vae = load_vae()
    ref = video_comparison(torch.load(ROOT/"checkpoints/video-v10.pt", map_location="cpu", weights_only=True))[0]
    world = ContinuousWorld().cuda().eval()
    path = checkpoint("direct", 20)
    world.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"])
    models = []
    for arm in ("deterministic", "diffusion"):
        s = torch.load(checkpoint(arm, 20, 22), map_location="cpu", weights_only=True)
        assert s["parent"] == digest(path)
        model = Renderer(arm == "diffusion").cuda().eval()
        model.load_state_dict(s["ema"])
        models.append(model)
    det, edm = models
    seeds = [17, 42]
    noise = {}
    ids = panel()[1]
    for seed in seeds:
        rng = torch.Generator(device="cuda").manual_seed(seed)
        noise[seed] = torch.cat([torch.randn(4, 8, 4, 16, 28, device="cuda", generator=rng) for _ in range(16)])
    rows = []

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.float().flatten(0, 1).split(8)]).unflatten(0, (-1, 8))

    for b in validation():
        past = {k: b[k] for k in ("context", "delta", "buttons", "weapon")}
        x = {k: v.cuda() for k, v in inputs(past).items()}
        y = pixels(b["target"].cuda())
        records = [dict(index=i) for i in b["index"].tolist()]

        def score(label, z):
            pred = pixels(z)
            values = metric(pred, y)
            for row, scores in zip(records, torch.stack(list(values.values()), 1).tolist()):
                row[label] = scores

        with torch.autocast("cuda", dtype=torch.bfloat16):
            prepared = edm.prepare(world, x)
            base = prepared[0]
            direct = base+det.sample(prepared, torch.zeros_like(base.flatten(0, 1)))
        score("V20", base)
        score("det", direct)
        for seed in seeds:
            eps = noise[seed][[ids.index(i) for i in b["index"].tolist()]].flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = ref.sample(past, eps, .75).reshape_as(base)
                sample = edm.sample(prepared, eps)
            score(f"V10-{seed}", pred)
            score(f"edm65-{seed}", base+.65*sample)
            score(f"edm-{seed}", base+sample)
        rows.extend(records)
    report = {}
    for label in ("V10", "V20", "det", "edm65", "edm"):
        keys = [label] if label in rows[0] else [f"{label}-{s}" for s in seeds]
        report[label] = torch.tensor([r[k] for r in rows for k in keys]).mean(0).tolist()
        print(label, report[label])
    (OUT/"perception-v22.json").write_text(json.dumps(dict(metrics=["lpips", "last", "static_excess"],
                                                            report=report, rows=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    audit()
