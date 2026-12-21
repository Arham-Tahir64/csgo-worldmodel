"""Joint trajectory prediction and motion-conditioned diffusion alongside frozen V7."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_decoder import euler_residual
from video_model import HORIZON
from video_v4 import MovementMemory, recent
from video_v5 import VideoV5


class MotionCondition(nn.Module):
    """Shared spatial memory and movement features for each noise level."""
    data_std = .6
    patch_size = 48
    drop_motion = True

    def __init__(self):
        super().__init__()
        self.memory = MovementMemory()
        self.register_buffer("freq", torch.logspace(-1, 1, 16))
        self.embed = nn.Sequential(nn.Linear(32 + 8 + 9, 128), nn.SiLU(), nn.Linear(128, 192))
        self.position = nn.Parameter(torch.randn(1, HORIZON, 112, 96) * .04)
        self.query = nn.Linear(self.patch_size, 96)
        self.kv = nn.Linear(128, 192)
        self.read = nn.Linear(96, 96)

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
        elif self.training and self.drop_motion:
            # Train the matched no-translation control as well.
            xyz = xyz * (torch.rand(len(ctx), 1, 1, device=ctx.device) >= .1)
        controls = torch.cat((orientation.sin(), orientation.cos(), xyz), -1)
        last = ctx[:, -1].repeat_interleave(HORIZON, dim=0)
        return (self.heads(key), self.heads(value), controls, last), velocity

    def attend(self, patches, sigma, key, value, controls):
        b, t = controls.shape[:2]
        phase = sigma.flatten(1).log() * self.freq
        emb = torch.cat((phase.sin(), phase.cos(), controls.flatten(0, 1)), -1)
        scale, shift = self.embed(emb).reshape(b, t, 1, 192).chunk(2, -1)
        query = self.query(patches).reshape(b, t, 112, 96)
        # Predicted translation modulates the spatial queries at every noise level.
        query = (query + self.position) * (1 + scale) + shift
        q = self.heads(query.flatten(1, 2)).to(key.dtype)
        attended = F.scaled_dot_product_attention(q, key, value)
        x = query + self.read(attended.transpose(1, 2).flatten(2)).reshape_as(query)
        return x.reshape(b*t, 8, 14, 96).permute(0, 3, 1, 2)

    def movement_loss(self, velocity, truth):
        return (F.smooth_l1_loss(velocity, truth, beta=.1)
                + .25 * F.l1_loss(velocity.cumsum(1), truth.cumsum(1)))


class MotionDenoiser(MotionCondition):
    """An EDM residual estimate with the same parameterization as the V3 denoiser."""
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(36, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                   nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                   nn.Conv2d(64, 4, 3, padding=1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, noisy, sigma, base, key, value, controls, last):
        norm = (sigma.square() + self.data_std**2).sqrt()
        images = torch.cat((noisy/norm, base, last), 1)
        patches = F.pixel_unshuffle(images, 2).flatten(2).transpose(1, 2)
        spatial = F.pixel_shuffle(self.attend(patches, sigma, key, value, controls), 2)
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
        return edm + .2 * self.movement_loss(vel, batch["velocity"])


class LayoutDenoiser(MotionCondition):
    """Predict layout changes in a learned basis weighted by signed displacement and distance."""
    patch_size = 36
    drop_motion = False

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(132, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
                                   nn.Conv2d(96, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                   nn.Conv2d(64, 16, 3, padding=1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, layout, sigma, base, key, value, controls, last):
        images = torch.cat((layout, F.pixel_unshuffle(base, 2), F.pixel_unshuffle(last, 2)), 1)
        x = self.attend(images.flatten(2).transpose(1, 2), sigma, key, value, controls)
        basis = self.local(torch.cat((x, images), 1)).float().unflatten(1, (4, 4))
        displacement = controls[..., 11:14].flatten(0, 1) * HORIZON
        distance = displacement.norm(dim=-1, keepdim=True)
        coeff = torch.cat((displacement, distance), -1) / (1. + distance)
        return .65 * (basis * coeff[:, :, None, None, None]).sum(1).tanh()

    def layout_loss(self, pred, target, batch):
        return F.l1_loss(pred, target)

    def objective(self, batch):
        base = batch["coarse"].float().flatten(0, 1)
        cond, velocity = self.prepare(batch["context"].float(), batch["delta"].float(), batch["buttons"])
        target = F.avg_pool2d(batch["target"].float().flatten(0, 1), 2)
        layout = batch["layout"].float().flatten(0, 1)
        sigma = batch["sigma"].repeat_interleave(HORIZON).reshape(-1, 1, 1, 1)
        pred = layout + self(layout, sigma, base, *cond)
        return self.layout_loss(pred, target, batch) + .2 * self.movement_loss(velocity, batch["velocity"])


class TemporalLayout(LayoutDenoiser):
    """V10 adds supervision on local changes, including the observation-to-forecast edge."""
    def layout_loss(self, pred, target, batch):
        last = F.avg_pool2d(batch["context"][:, -1].float(), 2)

        def changes(x):
            sequence = x.unflatten(0, (len(last), HORIZON))
            return torch.cat((last[:, None], sequence), dim=1).diff(dim=1).flatten(0, 1)

        def magnitude(x):
            # Measure movement across 4x4 layout neighborhoods to penalize localized flicker.
            return (F.avg_pool2d(x.square().mean(1, keepdim=True), (4, 4), (4, 2)) + 1e-6).sqrt()

        dp, dt = changes(pred), changes(target)
        return (F.l1_loss(pred, target) + .15 * F.l1_loss(dp, dt)
                + .4 * F.l1_loss(magnitude(dp), magnitude(dt)))


class VideoV8(VideoV5):
    def __init__(self, saved):
        super().__init__(saved["v7"])
        self.requires_grad_(False)
        self.denoiser = DENOISERS[saved["model_kind"]]().cuda()
        self.denoiser.load_state_dict(saved["ema"])
        self.zero_motion = False
        self.reverse_motion = False

    @torch.no_grad()
    def compare_parent(self, batch, noise, strength):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().sample(batch, noise, strength)

    def prepare_sampler(self, batch, transition=None):
        ctx, delta = batch["context"].cuda().float(), batch["delta"].cuda().float()
        buttons = batch["buttons"].cuda()
        frozen = self.parent.prepare(recent(batch))
        base = frozen[0]
        aux, motion = self.denoiser.prepare(ctx, delta, buttons, zero_motion=self.zero_motion)
        if transition is not None:
            base = transition(frozen, ctx, delta, buttons, motion)
            frozen = (base, *frozen[1:])
        if self.reverse_motion:
            key, value, controls, last = aux
            aux = (key, value, torch.cat((controls[..., :8], -controls[..., 8:]), -1), last)
        # Keep the original turn model dominant on abrupt rotations.
        turn = delta[:, -HORIZON:].norm(dim=-1)
        mix = (.12 + .38 * torch.exp(-turn/10)).reshape(-1, 1, 1, 1)

        def predict(z, sigma):
            original = self.parent(z, sigma, *frozen)
            if isinstance(self.denoiser, LayoutDenoiser):
                correction = self.denoiser(F.avg_pool2d(base+original, 2), sigma, base, *aux)
                # The same additive change within a 2x2 patch preserves its fine structure.
                weight = sigma.square() / (sigma.square() + .36)
                return original + mix * weight * correction.repeat_interleave(2, -2).repeat_interleave(2, -1)
            motion = self.denoiser(z, sigma, base, *aux)
            return torch.lerp(original, motion, mix)

        return predict, base, ctx, delta, buttons, motion

    @torch.no_grad()
    def diffuse(self, batch, noise, strength=.75, transition=None):
        predict, base, ctx, delta, buttons, motion = self.prepare_sampler(batch, transition)
        residual = euler_residual(predict, noise, (), steps=8)
        source = (base + strength * residual).reshape(-1, HORIZON, 4, 16, 28)
        return source, ctx, delta, buttons, motion

    @torch.no_grad()
    def forecast(self, batch, noise, strength=.75, transition=None):
        source, ctx, delta, buttons, motion = self.diffuse(batch, noise, strength, transition)
        refined, velocity = self.refiner(ctx, delta, buttons, source)
        inputs = (source, refined, ctx[:, -1:], delta, velocity)
        return self.mixer(*inputs), inputs, motion

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        return self.forecast(batch, noise, strength)[0].flatten(0, 1)


DENOISERS = {"video_v8": MotionDenoiser, "video_v9": LayoutDenoiser, "video_v10": TemporalLayout}
