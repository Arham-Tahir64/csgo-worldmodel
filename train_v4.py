"""Train the 16-frame movement and detail refiner on frozen V3 rollouts."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from cache_v4 import CACHE, digest
from cs2_data import ROOT
from video_v4 import Refinement
from video_v5 import DetailMixer, TemporalMixer


class Perceptual(nn.Module):
    """Backpropagate through a frozen VAE decoder and early ImageNet features."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        from test_dreamer_detail import load_vae
        self.vae = load_vae().float()
        del self.vae.encoder
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.net = nn.Sequential(*list(resnet18(weights=weights).children())[:6])
        self.register_buffer("mean", torch.tensor(weights.transforms().mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(weights.transforms().std).view(1, 3, 1, 1))
        self.requires_grad_(False).eval().cuda()

    def features(self, z):
        rgb = self.vae.decode(z / self.vae.config.scaling_factor).sample.float()
        return self.net(((rgb * .5 + .5).clamp(0, 1) - self.mean) / self.std).float()

    def forward(self, pred, target):
        return F.l1_loss(self.features(pred), self.features(target))


def contrast(z):
    x = z.flatten(0, 1)
    return (F.avg_pool2d(x.square(), 4) - F.avg_pool2d(x, 4).square()).clamp_min(1e-6).sqrt()


def objective(net, data, strength, perceptual=None, frame=0):
    forecast = data["coarse"].float() + strength * data["residual"].float()
    pred, velocity = net(data["context"].float(), data["delta"].float(), data["buttons"], forecast)
    target, v = data["target"].float(), data["velocity"]
    # The sample rate is constant, so first differences of velocity are proportional to acceleration.
    movement = F.smooth_l1_loss(velocity, v, beta=.1)
    movement += .5 * F.smooth_l1_loss(velocity.diff(dim=1), v.diff(dim=1), beta=.1)
    movement += .25 * F.l1_loss(velocity.cumsum(1), v.cumsum(1))
    detail = F.l1_loss(contrast(pred), contrast(target))
    loss = F.l1_loss(pred, target) + .3 * detail + .25 * movement
    loss += .1 * F.l1_loss(pred.diff(dim=1), target.diff(dim=1))
    if perceptual is not None:
        loss += .4 * perceptual(pred[:1, frame], target[:1, frame])
    return loss


def mixer_objective(net, refiner, data, strength):
    """Preserve contrast and motion energy while keeping the output spatially accurate."""
    source = data["coarse"].float() + strength * data["residual"].float()
    context, delta = data["context"].float(), data["delta"].float()
    with torch.no_grad():
        refined, velocity = refiner(context, delta, data["buttons"], source)
    pred = net(source, refined, context[:, -1:], delta, velocity)
    target = data["target"].float()
    if isinstance(net, TemporalMixer):
        # Penalize inaccurate changes directly, with an explicit spatial contrast term.
        last = context[:, -1:]
        changes = torch.cat((last, pred), 1).diff(dim=1)
        truth = torch.cat((last, target), 1).diff(dim=1)
        return (F.l1_loss(pred, target) + .5 * F.l1_loss(changes, truth)
                + .7 * F.l1_loss(contrast(pred), contrast(target)))

    def motion_energy(x):
        return (x.diff(dim=1).square().mean((2, 3, 4)) + 1e-6).sqrt()
    return (F.l1_loss(pred, target) + .85 * F.l1_loss(contrast(pred), contrast(target))
            + .25 * F.l1_loss(motion_energy(pred), motion_energy(target)))


def train(args):
    path = args.checkpoint
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or another --checkpoint.")
    torch.manual_seed(71)
    rng = torch.Generator().manual_seed(71)
    saved = torch.load(path if args.resume else args.base, map_location="cpu", weights_only=True)
    kind = f"video_v{args.version}"
    # Compare the two temporal filters starting from the same V5 weights.
    expected = kind if args.resume else f"video_v{min(args.version-1, 5)}"
    if saved["model_kind"] != expected:
        raise ValueError(f"Expected {expected} weights")
    mixing = args.version >= 5
    if mixing:
        v4 = saved["v4"] if args.resume or args.version >= 6 else {
            k: saved[k] for k in ("model_kind", "step", "parent", "ema")}
        sha = saved["parent_hash"]
    elif args.resume:
        parent, sha = saved["parent"], saved["parent_hash"]
    else:
        parent = {k: saved[k] for k in ("model_kind", "step", "parent", "ema", "world")}
        sha = digest(args.base)
    start = saved["step"] if args.resume else 0
    if args.steps <= start:
        raise SystemExit(f"Already at {start} steps")
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    if cache["parent_hash"] != sha:
        raise ValueError("Training cache was prepared with different V3 weights")
    if (args.resume or mixing) and not torch.equal(cache["indices"], saved["indices"]):
        raise ValueError("Training windows changed")
    tensors = {k: x.cuda() for k, x in cache["tensors"].items()}
    if mixing:
        refiner = Refinement().cuda().eval().requires_grad_(False)
        refiner.load_state_dict(v4["ema"])
        if args.version >= 6:
            net = TemporalMixer(bounded=args.version == 7).cuda()
            if not args.resume:
                net.spatial.load_state_dict(saved["ema"])
        else:
            net = DetailMixer().cuda()
    else:
        net = Refinement().cuda()
        features = Perceptual()
    params = [p for p in net.parameters() if p.requires_grad]
    ema = deepcopy(net).eval()
    avg = [p for p in ema.parameters() if p.requires_grad]
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=2e-4, fused=True)
    if args.resume:
        net.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{sum(p.numel() for p in params):,} trainable parameters, "
          f"{len(cache['indices'])} cached windows, batch {args.batch_size}", flush=True)
    clock = perf_counter()
    running = torch.zeros((), device="cuda")
    last = start
    for step in range(start+1, args.steps+1):
        idx = torch.randint(len(cache["indices"]), (args.batch_size,), generator=rng).cuda()
        batch = {k: x.index_select(0, idx) for k, x in tensors.items()}
        strength = torch.rand(args.batch_size, 1, 1, 1, 1, device="cuda") * .25 + .75
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if mixing:
                loss = mixer_objective(net, refiner, batch, strength)
            else:
                # Stagger VAE work and cycle through all future times.
                loss = objective(net, batch, strength, features if (step-1) % 16 == 0 else None,
                                 ((step-1) // 16) % 8)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(.005, 1 / step))
            running.add_(loss.detach())
        if step == start+1 or step % 250 == 0 or step == args.steps:
            print(f"step {step} mean loss {running.item()/(step-last):.5f} "
                  f"elapsed {perf_counter()-clock:.1f}s peak allocated "
                  f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB "
                  f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
            running.zero_()
            last = step
        if step % 1000 == 0 or step == args.steps:
            state = dict(model_kind=kind, step=step, parent_hash=sha,
                         indices=cache["indices"], probe=saved["probe"], model=net.state_dict(),
                         ema=ema.state_dict(), optimizer=opt.state_dict(), sampler=rng.get_state(),
                         cuda_rng=torch.cuda.get_rng_state())
            state.update({"v4": v4} if mixing else {"parent": parent})
            tmp = path.with_name(path.name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v5", action="store_const", const=5, dest="version", help="Train a spatial mixer")
    versions.add_argument("--v6", action="store_const", const=6, dest="version", help="Train a temporal mixer")
    versions.add_argument("--v7", action="store_const", const=7, dest="version", help="Train a bounded temporal mixer")
    parser.set_defaults(version=4)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.base = args.base or ROOT / f"checkpoints/video-v{min(args.version-1, 5)}.pt"
    args.checkpoint = args.checkpoint or ROOT / f"checkpoints/video-v{args.version}.pt"
    if min(args.batch_size, args.steps) < 1:
        parser.error("Steps and batch size must be positive")
    train(args)
