"""Small differentiable approximation to average-pooled VAE luminance, for training only."""
import json

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from cache_v4 import digest
from cs2_data import CS2Windows, ROOT
from experiment_v25 import build
from screen import validation, OUT
from test_dreamer_detail import load_vae, decode
from train_v20 import inputs, checkpoint

BASE = checkpoint("steady", 27, 31)
PATH = ROOT/"checkpoints/layout-proxy-33.pt"


def proxy():
    return nn.Sequential(nn.Conv2d(4, 48, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(48, 16, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(16, 1, 2, stride=2)).cuda()


def gradients(z):
    return torch.cat([z.diff(dim=d).flatten(1) for d in (-1, -2)], 1)


@torch.no_grad()
def pairs(vae, world, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = world(**{k: v.cuda() for k, v in inputs(b).items()})
    z = torch.cat((b["target"].cuda().float(), pred)).flatten(0, 1)
    target = torch.cat([F.avg_pool2d(decode(vae, part).mean(1, keepdim=True), 16) for part in z.split(8)])
    return z, target


def fit():
    if PATH.exists():
        raise FileExistsError(PATH)
    torch.manual_seed(33)
    saved = torch.load(BASE, map_location="cpu", weights_only=True)
    vae, world = load_vae(), build(saved).eval().cuda()
    ds = CS2Windows("train", context=16, horizon=8)
    ids = saved["indices"][torch.randperm(len(saved["indices"]))[:128]].sort().values
    samples = [pairs(vae, world, default_collate([ds[i] for i in chunk.tolist()])) for chunk in ids.split(8)]
    x, y = [torch.cat(parts) for parts in zip(*samples)]
    print("Fitting on", len(x), "training images", flush=True)
    net = proxy()
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, fused=True)
    for i in range(2500):
        idx = torch.randint(len(x), (64,), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(net(x[idx]), y[idx], beta=.03)
        loss.backward()
        opt.step()
    net.eval()
    stats = []
    with torch.no_grad():
        for b in validation():
            z, t = pairs(vae, world, b)
            p = net(z)
            score = torch.stack(((p-t).abs().mean((1, 2, 3))*255,
                                 F.cosine_similarity(gradients(p), gradients(t), dim=1)), 1)
            stats.append(score.reshape(2, -1, 2))
    result = torch.cat(stats, dim=1).mean(1)
    print("Target and forecast MAE, gradient cosine", result.tolist(), flush=True)
    if not (result[:, 1] > .9).all() or not (result[:, 0] < 5).all():
        raise ValueError("Proxy agreement too low to use")
    torch.save(dict(model=net.state_dict(), parent=digest(BASE), ids=ids, scores=result), PATH)
    (OUT/"layout-proxy-33.json").write_text(json.dumps(dict(scores=result.tolist(), hash=digest(PATH))))


if __name__ == "__main__":
    fit()
