"""Three-step diffusion of local residuals with fixed V15 latent tile averages."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v4 import HORIZON


def detail(x):
    low = F.avg_pool2d(x, 2)
    return x - low.repeat_interleave(2, -2).repeat_interleave(2, -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(6, 48, affine=False)
        self.condition = nn.Linear(64, 96)
        self.residual = nn.Sequential(nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1),
                                      nn.GroupNorm(6, 48), nn.SiLU(), nn.Conv2d(48, 48, 3, padding=1))

    def forward(self, x, t):
        gain, shift = self.condition(t).chunk(2, -1)
        x0 = self.norm(x)*(1+gain[:, :, None, None]) + shift[:, :, None, None]
        return x + self.residual(x0)


class DetailEDM(nn.Module):
    data_std = .46

    def __init__(self):
        super().__init__()
        self.register_buffer("bands", torch.logspace(-1, 1, 16))
        self.embed = nn.Sequential(nn.Linear(37, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(16, 48, 3, padding=1)
        self.blocks = nn.ModuleList(Block() for _ in range(3))
        self.read = nn.Sequential(nn.GroupNorm(6, 48), nn.SiLU(), nn.Conv2d(48, 4, 3, padding=1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, source, last, velocity, delta, noise, sigma=None):
        # Each query has two preceding estimates and the current diffusion source.
        context = torch.cat((last[:, None].expand(-1, 2, -1, -1, -1), source), 1)
        stack = torch.cat((context[:, :-2], context[:, 1:-1], source), 2).flatten(0, 1)
        controls = torch.cat((velocity, delta/30), 2).flatten(0, 1)

        def denoise(z, level):
            norm = (level.square()+self.data_std**2).sqrt()
            phase = level.flatten(1).log()*self.bands
            cond = self.embed(torch.cat((controls, phase.sin(), phase.cos()), 1))
            x = self.stem(torch.cat((z/norm, stack), 1))
            for block in self.blocks:
                x = block(x, cond)
            return ((self.data_std/norm).square()*z
                    + level*self.data_std/norm*detail(self.read(x).float()))

        if sigma is not None:
            return denoise(noise, sigma)
        z = detail(noise) * (3 / (.75**.5))
        for high, low in ((3., .55), (.55, .075), (.075, 0.)):
            clean = denoise(z, z.new_full((len(z), 1, 1, 1), high))
            z = clean + low/high*(z-clean)
        # Re-project after bounding. The mean of each 2x2 change stays zero.
        return source.flatten(0, 1) + .30*detail(.9*(z/.9).tanh())

    def objective(self, b, noise, sigma):
        target = detail((b["target"]-b["source"]).flatten(0, 1))
        noisy = target + sigma*detail(noise)/(.75**.5)
        estimate = self(b["source"], b["last"], b["velocity"], b["delta"], noisy, sigma)
        weight = sigma.reciprocal().square()+self.data_std**-2
        return (weight*(estimate-target).square()).mean()


def detail_noise(initial):
    # Seed a second stream per clip from its first noise value. All control
    # interventions share the same sample, even when the batch is regrouped.
    keys = initial[::HORIZON, 0, 0, 0].contiguous().view(torch.int32).cpu().tolist()
    rng = torch.Generator(device=initial.device)
    return torch.cat([torch.randn(HORIZON, *initial.shape[1:], device=initial.device,
                                  generator=rng.manual_seed((k & 0xffffffff) + 180000))
                      for k in keys])
