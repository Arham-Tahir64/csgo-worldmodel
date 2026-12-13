"""Conditional diffusion of the residual between an imagined latent and the recorded latent."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from spatial_dreamer import SpatialDreamer


class DenoiseBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, 64, affine=False)
        self.modulate = nn.Linear(64, 128)
        self.layers = nn.Sequential(nn.SiLU(), nn.Conv2d(64, 64, 3, padding=dilation, dilation=dilation),
                                    nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1))

    def forward(self, x, time):
        scale, shift = self.modulate(time)[:, :, None, None].chunk(2, 1)
        return x + self.layers(self.norm(x) * (1 + scale) + shift)


class DiffusionDecoder(nn.Module):
    data_std = 0.6

    def __init__(self, reference=False):
        super().__init__()
        self.condition = nn.Sequential(nn.Conv2d(96, 64, 1), nn.PixelShuffle(2))
        self.register_buffer("frequencies", torch.logspace(-1, 1, 16))
        self.time = nn.Sequential(nn.Linear(33, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(24, 64, 3, padding=1)
        self.reference = nn.Conv2d(6, 64, 3, padding=1) if reference else None
        if reference:
            nn.init.zeros_(self.reference.weight)
            nn.init.zeros_(self.reference.bias)
        self.blocks = nn.ModuleList(DenoiseBlock(d) for d in (1, 2, 2, 1))
        self.head = nn.Conv2d(64, 4, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, noisy, sigma, base, state, horizon, reference):
        # EDM skip, input and output scales for the latent residual.
        norm = (sigma.square() + self.data_std ** 2).sqrt()
        phase = sigma.flatten(1).log() * self.frequencies
        time = self.time(torch.cat((phase.sin(), phase.cos(), horizon[:, None] / 8), 1))
        x = self.stem(torch.cat((noisy / norm, base, self.condition(state)), 1))
        if self.reference is not None:
            x = x + self.reference(reference)
        for block in self.blocks:
            x = block(x, time)
        return (self.data_std / norm).square() * noisy + (sigma * self.data_std / norm) * self.head(x)

    def loss(self, target, base, state, horizon, reference):
        residual = target - base
        sigma = (torch.randn_like(target[:, :1, :1, :1]) * 1.2 - .8).exp().clamp(.002, 10)
        noisy = residual + sigma * torch.randn_like(residual)
        clean = self(noisy, sigma, base, state, horizon, reference)
        weight = sigma.reciprocal().square() + self.data_std ** -2
        return (weight * (clean - residual).square()).mean()

    @torch.no_grad()
    def sample(self, base, state, horizon, reference, noise, steps=8):
        return base + euler_residual(self, noise, (base, state, horizon, reference), steps)


def euler_residual(denoise, noise, conditioning, steps):
    # Descending power-law noise levels with a final Euler step to zero.
    schedule = torch.linspace(5 ** (1/7), .015 ** (1/7), steps, device=noise.device).pow(7)
    schedule = F.pad(schedule, (0, 1))
    z = noise * schedule[0]
    for high, low in zip(schedule[:-1], schedule[1:]):
        sigma = high.expand(len(noise), 1, 1, 1)
        clean = denoise(z, sigma, *conditioning)
        z = clean + (low / high) * (z - clean)
    return z


def frozen_dreamer(weights):
    model = SpatialDreamer()
    model.load_state_dict(weights)
    return model.cuda().eval().requires_grad_(False)


def condition_batch(model, batch):
    """The reference models are frozen. V3 also uses this path to train dynamics."""
    context = batch["context"].cuda().float()
    actions = model.actions(*(batch[k].cuda() for k in ("delta", "buttons", "weapon")))
    states = model.imagine_states(context, actions)
    horizon = torch.arange(1, states.size(1) + 1, device=context.device).repeat(len(context))
    state = states.flatten(0, 1)
    # Accumulated turn from the last observed frame up to each prediction.
    turns = batch["delta"][:, context.size(1)-1:].cuda().cumsum(1) / model.angle_scale
    turns = turns.flatten(0, 1)[:, :, None, None].expand(-1, -1, *context.shape[-2:])
    last = context[:, -1].repeat_interleave(states.size(1), dim=0)
    return model.decoder(state), state, horizon, torch.cat((last, turns), dim=1)


def train(args):
    path = args.checkpoint
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or another --checkpoint.")
    torch.manual_seed(17)
    generator = torch.Generator().manual_seed(17)
    saved = torch.load(path if args.resume else args.base, map_location="cpu", weights_only=True)
    expected = "diffusion" if args.resume else "spatial"
    if saved["model_kind"] != expected:
        raise SystemExit(f"Expected a {expected} checkpoint")
    world = frozen_dreamer(saved["world"] if args.resume else saved["model"])
    base_step = saved["base_step"] if args.resume else saved["step"]
    reference = saved.get("reference", False) if args.resume else args.reference
    if args.resume and args.reference and not reference:
        raise SystemExit("Resume requires the original reference setting")
    model = DiffusionDecoder(reference).cuda()
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    start = 0
    if args.resume:
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        generator.set_state(saved["sampler"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        start = saved["step"]
    windows = CS2Windows("train", horizon=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{sum(p.numel() for p in model.parameters()):,} decoder parameters, steps {start} to {args.steps}", flush=True)
    clock = perf_counter()
    for step in range(start + 1, args.steps + 1):
        indices = torch.randint(len(windows), (args.batch_size,), generator=generator).tolist()
        batch = default_collate([windows[i] for i in indices])
        base, state, horizon, ref = condition_batch(world, batch)
        target = batch["target"].cuda().float().flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(target, base, state, horizon, ref)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            rate = max(.01, 1 / step)
            for avg, param in zip(ema.parameters(), model.parameters()):
                avg.lerp_(param, rate)
        if step % 100 == 0 or step == start + 1 or step == args.steps:
            print(f"step {step}  loss {loss.item():.4f}  elapsed {perf_counter()-clock:.1f}s  "
                  f"peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB", flush=True)
        if step % 500 == 0 or step == args.steps:
            tmp = path.with_suffix(".pt.tmp")
            torch.save(dict(model_kind="diffusion", step=step, base_step=base_step, reference=reference,
                            world=world.state_dict(), model=model.state_dict(), ema=ema.state_dict(),
                            optimizer=opt.state_dict(), sampler=generator.get_state(),
                            cuda_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "checkpoints/spatial-detail.pt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/diffusion.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reference", action="store_true", help="Condition on the last observed latent and cumulative turn")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8, help="Number of eight-frame sequences")
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("Steps and batch size must be positive")
    train(args)
