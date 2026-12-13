"""Joint trajectory prediction and motion-conditioned diffusion alongside frozen V7."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_decoder import euler_residual
from video_model import HORIZON
from video_v4 import MovementMemory, recent
from video_v5 import VideoV5


class MotionDenoiser(nn.Module):
    """An EDM residual estimate with the same parameterization as the V3 denoiser."""
    data_std = .6

    def __init__(self):
        super().__init__()
        self.memory = MovementMemory()
        self.register_buffer("freq", torch.logspace(-1, 1, 16))
        self.embed = nn.Sequential(nn.Linear(32 + 8 + 9, 128), nn.SiLU(), nn.Linear(128, 192))
        self.position = nn.Parameter(torch.randn(1, HORIZON, 112, 96) * .04)
        self.query = nn.Linear(48, 96)
        self.kv = nn.Linear(128, 192)
        self.read = nn.Linear(96, 96)
        self.local = nn.Sequential(nn.Conv2d(36, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                   nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                   nn.Conv2d(64, 4, 3, padding=1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    @staticmethod
    def heads(x):
        return x.unflatten(-1, (3, 32)).transpose(1, 2)

    def prepare(self, ctx, delta, buttons, *, zero_motion=False):
        memory, _, velocity = self.memory.observe(ctx, delta, buttons)
        key, value = self.kv(memory).chunk(2, -1)
        angles = delta[:, -HORIZON:].deg2rad()
        orientation = torch.cat((angles, angles.cumsum(1)), -1)
        xyz = torch.cat((velocity, velocity.cumsum(1)/HORIZON,
                         F.pad(velocity.diff(dim=1), (0, 0, 1, 0))), -1)
        if zero_motion:
            xyz = torch.zeros_like(xyz)
        elif self.training:
            # Train the matched no-translation control as well.
            xyz = xyz * (torch.rand(len(ctx), 1, 1, device=ctx.device) >= .1)
        controls = torch.cat((orientation.sin(), orientation.cos(), xyz), -1)
        last = ctx[:, -1].repeat_interleave(HORIZON, dim=0)
        return (self.heads(key), self.heads(value), controls, last), velocity

    def forward(self, noisy, sigma, base, key, value, controls, last):
        b, t = controls.shape[:2]
        norm = (sigma.square() + self.data_std**2).sqrt()
        images = torch.cat((noisy/norm, base, last), 1)
        phase = sigma.flatten(1).log() * self.freq
        emb = torch.cat((phase.sin(), phase.cos(), controls.flatten(0, 1)), -1)
        scale, shift = self.embed(emb).reshape(b, t, 1, 192).chunk(2, -1)
        patches = F.pixel_unshuffle(images, 2).flatten(2).transpose(1, 2)
        query = self.query(patches).reshape(b, t, 112, 96)
        # Predicted translation modulates the spatial queries at every noise level.
        query = (query + self.position) * (1 + scale) + shift
        q = self.heads(query.flatten(1, 2)).to(key.dtype)
        attended = F.scaled_dot_product_attention(q, key, value)
        x = query + self.read(attended.transpose(1, 2).flatten(2)).reshape_as(query)
        spatial = F.pixel_shuffle(x.reshape(b*t, 8, 14, 96).permute(0, 3, 1, 2), 2)
        prediction = self.local(torch.cat((spatial, images), 1))
        return (self.data_std/norm).square()*noisy + sigma*self.data_std/norm * prediction

    def objective(self, batch):
        base = batch["coarse"].float().flatten(0, 1)
        cond, vel = self.prepare(batch["context"].float(), batch["delta"].float(), batch["buttons"])
        residual = batch["target"].float().flatten(0, 1) - base
        sigma = (torch.randn(len(vel), 1, 1, 1, device=base.device)*1.2 - .8).exp().clamp(.002, 10)
        sigma = sigma.repeat_interleave(HORIZON, 0)
        clean = self(residual + sigma*torch.randn_like(residual), sigma, base, *cond)
        edm = ((sigma.reciprocal().square() + self.data_std**-2) * (clean-residual).square()).mean()
        truth = batch["velocity"]
        motion = F.smooth_l1_loss(vel, truth, beta=.1) + .25 * F.l1_loss(vel.cumsum(1), truth.cumsum(1))
        return edm + .2 * motion


class VideoV8(VideoV5):
    def __init__(self, saved):
        super().__init__(saved["v7"])
        self.requires_grad_(False)
        self.denoiser = MotionDenoiser().cuda()
        self.denoiser.load_state_dict(saved["ema"])
        self.zero_motion = False

    @torch.no_grad()
    def compare_parent(self, batch, noise, strength):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().sample(batch, noise, strength)

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        ctx, delta = batch["context"].cuda().float(), batch["delta"].cuda().float()
        buttons = batch["buttons"].cuda()
        frozen = self.parent.prepare(recent(batch))
        base = frozen[0]
        aux, _ = self.denoiser.prepare(ctx, delta, buttons, zero_motion=self.zero_motion)
        # Keep the original turn model dominant on abrupt rotations.
        turn = delta[:, -HORIZON:].norm(dim=-1)
        mix = (.12 + .38 * torch.exp(-turn/10)).reshape(-1, 1, 1, 1)

        def predict(z, sigma):
            original = self.parent(z, sigma, *frozen)
            motion = self.denoiser(z, sigma, base, *aux)
            return torch.lerp(original, motion, mix)

        residual = euler_residual(predict, noise, (), steps=8)
        source = (base + strength * residual).reshape(-1, HORIZON, 4, 16, 28)
        refined, velocity = self.refiner(ctx, delta, buttons, source)
        return self.mixer(source, refined, ctx[:, -1:], delta, velocity).flatten(0, 1)
