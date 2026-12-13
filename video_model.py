"""Causal video diffusion adapter for the frozen spatial Dreamer and reference decoder."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_decoder import DiffusionDecoder, condition_batch, euler_residual, frozen_dreamer

WIDTH = 384
CONTEXT = 8
HORIZON = 8


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.kv = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, queries, memory, causal=False, camera=None):
        def heads(x):
            return x.unflatten(-1, (6, 64)).transpose(1, 2)
        q = self.query(queries)
        k, v = self.kv(memory).chunk(2, -1)
        if camera is not None:
            q = q + camera[0]
            k = k + camera[1]
        x = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=causal)
        return self.out(x.transpose(1, 2).flatten(2))


class VideoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(WIDTH, WIDTH * 2)
        self.norm = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.spatial = Attention()
        self.temporal = Attention()
        self.temporal_norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 4),
                                 nn.GELU(), nn.Linear(WIDTH * 4, WIDTH))

    def forward(self, x, controls):
        # Separate 112 spatial tokens and eight time steps to keep attention small.
        scale, shift = self.condition(controls).unsqueeze(2).chunk(2, -1)
        spatial = (self.norm(x) * (1 + scale) + shift).flatten(0, 1)
        x = x + self.spatial(spatial, spatial).reshape_as(x)
        time = self.temporal_norm(x).transpose(1, 2).flatten(0, 1)
        update = self.temporal(time, time, causal=True)
        x = x + update.unflatten(0, (len(x), x.size(2))).transpose(1, 2)
        return x + self.mlp(x)


class VideoAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Linear(96 + 3 * 16, WIDTH)
        self.history = nn.Linear(64, WIDTH)
        self.history_position = nn.Parameter(torch.randn(1, CONTEXT, 28, WIDTH) * .02)
        self.position = nn.Parameter(torch.randn(1, HORIZON, 112, WIDTH) * .02)
        self.memory = Attention()
        self.weapon = nn.Embedding(527, 8, padding_idx=0)
        self.controls = nn.Sequential(nn.Linear(32 + 12 + 8 + 8, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.blocks = nn.ModuleList(VideoBlock() for _ in range(4))
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 16))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def prepare(self, batch):
        context = batch["context"].cuda().float()
        b, length = context.shape[:2]
        # Older clips may provide fewer than eight observed frames at a round boundary.
        patches = F.pixel_unshuffle(context.flatten(0, 1), 4).flatten(2).transpose(1, 2)
        history = self.history(patches).unflatten(0, (b, length)) + self.history_position[:, -length:]
        delta, buttons, weapon = (batch[k][:, length-1:].cuda() for k in ("delta", "buttons", "weapon"))
        ids = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        angles = torch.cat((delta, delta.cumsum(1)), -1).deg2rad()
        controls = torch.cat((angles.sin(), angles.cos(), buttons.float(), self.weapon(ids)), -1)
        return history.flatten(1, 2), controls

    def forward(self, state, images, phase, history, controls, camera=None):
        b, steps = controls.shape[:2]
        phase = torch.cat((phase.sin(), phase.cos()), -1).unflatten(0, (b, steps))
        controls = self.controls(torch.cat((phase, controls), -1))
        features = torch.cat((state, F.pixel_unshuffle(images, 2)), 1)
        x = self.tokens(features.flatten(2).transpose(1, 2)).unflatten(0, (b, steps))
        x = x + self.position[:, :steps] + controls.unsqueeze(2)
        x = x + self.memory(x.flatten(1, 2), history, camera=camera).reshape_as(x)
        for block in self.blocks:
            x = block(x, controls)
        patches = self.output(x).flatten(0, 1).transpose(1, 2).reshape(b * steps, 16, 8, 14)
        return F.pixel_shuffle(patches, 2)


class VideoModel(nn.Module):
    def __init__(self, saved):
        super().__init__()
        if not saved.get("reference") or saved["model_kind"] not in ("diffusion", "video"):
            raise ValueError("Expected a spatial Dreamer reference diffusion or video checkpoint")
        self.world = frozen_dreamer(saved["world"])
        self.decoder = DiffusionDecoder(reference=True).cuda().eval().requires_grad_(False)
        self.decoder.load_state_dict(saved["decoder"] if saved["model_kind"] == "video" else saved["ema"])
        self.adapter = VideoAdapter().cuda()
        if saved["model_kind"] == "video":
            self.adapter.load_state_dict(saved["ema"])

    def prepare(self, batch):
        with torch.autocast("cuda", enabled=False):
            base = condition_batch(self.world, batch)
        return (*base, *self.adapter.prepare(batch))

    def forward(self, noisy, sigma, base, state, horizon, ref, history, controls, camera=None):
        clean = self.decoder(noisy, sigma, base, state, horizon, ref)
        norm = (sigma.square() + self.decoder.data_std ** 2).sqrt()
        images = torch.cat((noisy / norm, base, clean), 1)
        phase = sigma.flatten(1).log() * self.decoder.frequencies
        correction = self.adapter(state, images, phase, history, controls, camera)
        return clean + (sigma * self.decoder.data_std / norm) * correction

    def loss(self, batch, probe):
        condition = self.prepare(batch)
        base = condition[0]
        target = batch["target"].cuda().float()
        b, steps = target.shape[:2]
        residual = target.flatten(0, 1) - base
        # A common noise level per sequence makes temporal attention match inference.
        sigma = (torch.randn(b, 1, 1, 1, device=base.device) * 1.2 - .8).exp().clamp(.002, 10)
        sigma = sigma.repeat_interleave(steps, 0)
        clean = self(residual + sigma * torch.randn_like(residual), sigma, *condition)
        weight = sigma.reciprocal().square() + self.decoder.data_std ** -2
        diffusion = (weight * (clean - residual).square()).mean()
        frames = (clean + base).reshape_as(target)
        last = batch["context"][:, -1:].cuda().float()
        generated = torch.cat((last, frames), 1)
        truth = torch.cat((last, target), 1)
        motion = F.l1_loss(generated.diff(dim=1), truth.diff(dim=1))
        # Only supervise yaw: the separate real-pair probe is less reliable on pitch.
        yaw = batch["delta"][:, -steps:].cuda()
        logits = probe(generated)[:, :, 0].flatten(0, 1)
        labels = probe.labels(yaw)[:, :, 0].flatten()
        class_weights = logits.new_tensor([4, 3, 2, 1, 2, 3, 4], dtype=torch.float32)
        turn = F.cross_entropy(logits.float(), labels, weight=class_weights)
        return diffusion + .1 * motion + .025 * turn

    @torch.no_grad()
    def baseline(self, batch, noise, strength=.75, steps=8):
        """Reproduce the four-frame reference model on exactly the same future edges."""
        short = {"context": batch["context"][:, -4:]}
        short.update({k: batch[k][:, -(3 + HORIZON):] for k in ("delta", "buttons", "weapon")})
        base, state, horizon, ref = condition_batch(self.world, short)
        return torch.lerp(base, self.decoder.sample(base, state, horizon, ref, noise, steps), strength)

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75, steps=8):
        condition = self.prepare(batch)
        residual = euler_residual(self, noise, condition, steps)
        return condition[0] + strength * residual
