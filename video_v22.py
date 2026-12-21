"""Matched deterministic and diffusion readouts of actual V20 forecasts."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_decoder import DenoiseBlock, euler_residual


class Renderer(nn.Module):
    def __init__(self, stochastic, *, temporal=None):
        super().__init__()
        self.stochastic = stochastic
        self.register_buffer("freq", torch.logspace(-1, 1, 16))
        self.register_buffer("horizon", torch.arange(1, 9).float()/8)
        self.condition = nn.Sequential(nn.Linear(33+352, 128), nn.SiLU(), nn.Linear(128, 64))
        self.stem = nn.Conv2d(48, 64, 3, padding=1)
        self.blocks = nn.ModuleList(DenoiseBlock(d) for d in (1, 2, 2, 1))
        self.head = nn.Conv2d(64, 4, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.temporal = temporal
        if temporal is not None:
            self.links = nn.ModuleList(nn.Conv2d(64, 64, 1, bias=False) for _ in self.blocks)
            for link in self.links:
                nn.init.zeros_(link.weight)

    @staticmethod
    @torch.no_grad()
    def prepare(world, x):
        # The preceding image is always an actual prediction after the first edge.
        pred, features, _ = world.rollout(**x)
        last = x["context"][:, -1:].float()
        previous = torch.cat((last, pred[:, :-1]), 1)
        controls = world.controls(x["delta"], x["buttons"], x["weapon"])
        images = torch.cat((features, pred, previous, last.expand_as(pred)), 2)
        return pred, images.flatten(0, 1), controls.flatten(0, 1)

    def forward(self, noisy, sigma, images, controls):
        norm = (sigma.square()+.36).sqrt()
        phase = sigma.flatten(1).log()*self.freq
        time = self.horizon.repeat(len(noisy)//8)[:, None]
        code = self.condition(torch.cat((phase.sin(), phase.cos(), time, controls), 1))
        x = self.stem(torch.cat((images, noisy/norm), 1))
        for i, block in enumerate(self.blocks):
            x = block(x, code)
            if self.temporal is not None:
                src = x
                if self.temporal:
                    clip = x.unflatten(0, (-1, 8))
                    src = torch.cat((clip[:, :1], clip[:, :-1]), 1).flatten(0, 1)
                x = x+self.links[i](src)
        out = self.head(x).float()
        if self.stochastic:
            return (.6/norm).square()*noisy+(sigma*.6/norm)*out
        return out

    def objective(self, prepared, truth, noise, sigma):
        pred, images, controls = prepared
        residual = (truth-pred).flatten(0, 1)
        if self.stochastic:
            clean = self(residual+sigma*noise, sigma, images, controls)
            return ((sigma.reciprocal().square()+1/.36)*(clean-residual).square()).mean()
        err = self(torch.zeros_like(noise), torch.ones_like(sigma), images, controls)-residual
        return err.abs().mean()+.5*F.avg_pool2d(err, 2).abs().mean()

    def sample(self, prepared, noise):
        pred, images, controls = prepared
        if self.stochastic:
            out = euler_residual(self, noise, (images, controls), steps=8)
        else:
            out = self(torch.zeros_like(noise), torch.ones_like(noise[:, :1, :1, :1]), images, controls)
        return out.reshape_as(pred)
