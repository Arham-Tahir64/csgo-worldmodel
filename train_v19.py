"""Probe the V10 state bottleneck. Only D is an open-loop readout."""
import argparse
import json
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from cache_v4 import digest
from cache_v13 import BASE, balanced
from cs2_data import CS2Windows, ROOT
from screen import validation, measure
from test_dreamer_detail import OUT, load_vae
from video_v3 import video_comparison
from video_v4 import recent

NAMES = ("A hard", "B soft", "C encoder", "D forecast")
PATH = ROOT/"checkpoints/video-v19.pt"


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1),
                                    nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1))

    def forward(self, x):
        return x+self.layers(x)


def head():
    return nn.Sequential(nn.Conv2d(96, 128, 3, padding=1), Block(), Block(),
                         nn.Conv2d(128, 16, 3, padding=1), nn.PixelShuffle(2)).cuda()


@torch.no_grad()
def features(world, batch):
    b = recent(batch)
    ctx = b["context"].cuda().float()
    actions = world.actions(*(b[k].cuda() for k in ("delta", "buttons", "weapon")))
    free = world.imagine_states(ctx, actions).flatten(0, 1)
    truth = batch["target"].cuda().float()
    states, _, post = world.observe(torch.cat((ctx, truth), 1), actions, sample=False)[:3]
    obs = states[:, -8:].flatten(0, 1)
    y = truth.flatten(0, 1)
    h = obs[:, :32]
    enc = world.encoder(y)
    def pack(h, z):
        return torch.cat((h, 4*z), 1)
    return {"A": pack(h, obs[:, 32:]), "B": pack(h, post[:, -8:].flatten(0, 1).flatten(1, 2)),
            "C": torch.cat((h, F.pad(enc, (0, 0, 0, 0, 0, 16))), 1),
            "D": pack(free[:, :32], free[:, 32:]), "y": y,
            "posterior": world.decoder(obs), "open": world.decoder(free)}


def cache(world, batches):
    rows = {}
    for batch in batches:
        for k, v in features(world, batch).items():
            rows.setdefault(k, []).append(v.half().cpu())
    return {k: torch.cat(v) for k, v in rows.items()}


def fit(key, data, val, steps):
    torch.manual_seed(19)
    model = head()
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, fused=True)
    x, y = (data[k].cuda() for k in (key, "y"))
    vx, vy = (val[k].cuda() for k in (key, "y"))
    ids = torch.randint(len(x), (steps, 32), device="cuda")
    curve = []
    for step, i in enumerate(ids.unbind(), 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.l1_loss(model(x.index_select(0, i).float()), y.index_select(0, i).float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 500 == 0 or step == steps:
            with torch.no_grad():
                pred = torch.cat([model(b.float()) for b in vx.split(64)])
                curve.append(float(F.l1_loss(pred, vy.float())))
            print(key, step, "latent MAE", round(curve[-1], 5), flush=True)
    return model.cpu().eval(), curve


def run(tiny):
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    assert saved["model_kind"] == "video_v10" and saved["step"] == 25000
    world = video_comparison(saved)[0].parent.world.eval().requires_grad_(False)
    ds = CS2Windows("train", context=16, horizon=8)
    indices, _ = balanced(ds, 1024)
    small = indices[torch.randperm(len(indices), generator=torch.Generator().manual_seed(19))[:32]]

    def train_batches(ids):
        for chunk in ids.split(32):
            yield default_collate([ds[i] for i in chunk.tolist()])

    subset = cache(world, train_batches(small))
    check = {}
    for label in NAMES:
        key = label[0]
        baseline = subset["open" if key == "D" else "posterior"]
        initial = float(F.l1_loss(baseline.float(), subset["y"].float()))
        _, curve = fit(key, subset, subset, 2000)
        check[key] = dict(baseline=initial, curve=curve)
        print(key, initial, "->", curve[-1], flush=True)
        if curve[-1] > .8*initial:
            raise RuntimeError("Failed 32-window fit")
    (OUT/"v19-small.json").write_text(json.dumps(check, indent=2))
    if tiny:
        return
    if PATH.exists():
        raise FileExistsError(PATH)
    val = cache(world, validation())
    training = cache(world, train_batches(indices))
    models, curves = {}, {}
    for label in NAMES:
        key = label[0]
        models[key], curves[key] = fit(key, training, val, 2000)
    del training
    stats = dict(curves=curves, check=check, seconds=perf_counter()-start,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                 allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 parameters=sum(p.numel() for p in models["A"].parameters()), parent=digest(BASE))
    print(stats, flush=True)
    torch.save(dict(model_kind="probe_v19", indices=indices, step=2000, stats=stats,
                    heads={k: m.state_dict() for k, m in models.items()}), PATH)
    (OUT/"v19-training.json").write_text(json.dumps(stats, indent=2))
    evaluate(world, models)


@torch.no_grad()
def evaluate(world, models):
    for model in models.values():
        model.cuda().eval()

    def batches():
        for b in validation():
            x = features(world, b)
            def stack(z):
                return z.reshape_as(b["target"])
            preds = {"Frozen post": stack(x["posterior"]), "Frozen open": stack(x["open"])}
            for label in NAMES:
                preds[label] = stack(models[label[0]](x[label[0]]))
            yield b, preds
    measure(load_vae(), batches(), "v19")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Only run the memorization test")
    run(parser.parse_args().tiny)
