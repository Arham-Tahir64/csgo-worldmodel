"""Learn how much temporal filtering to retain under predicted translation."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v3 import patch_centers
from video_v4 import HORIZON
from video_v5 import smooth
from video_v8 import VideoV8


class MotionGate(nn.Module):
    """A bounded interpolation between two predictions for the same frame."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 1, 1))

    def forward(self, raw, filtered, velocity, delta, context):
        last = context[:, -1:]
        prev = torch.cat((last, filtered[:, :-1]), dim=1)
        controls = torch.cat((velocity, velocity.cumsum(1)/HORIZON,
                              delta[:, -HORIZON:]/30), -1)
        fields = controls[..., None, None].expand(-1, -1, -1, *raw.shape[-2:])
        x = torch.cat((raw, filtered, prev, last.expand_as(raw), fields), dim=2)
        gate = self.net(x.flatten(0, 1)).float().sigmoid().unflatten(0, raw.shape[:2])
        # Stationary predictions keep the existing filter. The gate cannot add new noise.
        speed = velocity.norm(dim=-1)[..., None, None, None]
        return torch.lerp(filtered, raw, .65 * (1 - torch.exp(-3*speed)) * gate)

    def objective(self, b):
        context = b["context"].float()
        last = context[:, -1:]
        pred = self(b["raw"].float(), b["filtered"].float(), b["velocity"].float(), b["delta"].float(), context)
        truth = b["target"].float()

        def change(x):
            return torch.cat((last, x), 1).diff(dim=1).flatten(0, 1)

        def magnitude(d):
            return (F.avg_pool2d(d.square().mean(1, keepdim=True), 4) + 1e-6).sqrt()

        dp, dt = change(pred), change(truth)
        return (F.l1_loss(pred, truth) + .2 * F.l1_loss(dp, dt)
                + .55 * F.l1_loss(magnitude(dp), magnitude(dt)))


class HistoryDetail(nn.Module):
    """Read appearance features from four observed frames at two-by-two latent resolution."""
    def __init__(self):
        super().__init__()
        xy = patch_centers(8, 14).unsqueeze(-1) * torch.pi * (2. ** torch.arange(5))
        self.register_buffer("xy", torch.cat((xy.sin(), xy.cos()), -1).flatten(1))
        self.memory = nn.Sequential(nn.Linear(16+20+5, 96), nn.SiLU(), nn.Linear(96, 128))
        self.query = nn.Sequential(nn.Linear(48+20+11, 96), nn.SiLU(), nn.Linear(96, 64))
        self.decode = nn.Sequential(nn.Conv2d(16+12, 64, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(64, 48, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(48, 5, 3, padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def tokens(self, x, controls):
        b, t = x.shape[:2]
        tiles = F.pixel_unshuffle(x.flatten(0, 1), 2).flatten(2).transpose(1, 2)
        pos = self.xy.expand(b*t, -1, -1)
        features = controls.flatten(0, 1).unsqueeze(1).expand(-1, len(self.xy), -1)
        return torch.cat((tiles, pos, features), -1).reshape(b, t*len(self.xy), -1)

    def forward(self, raw, filtered, velocity, delta, context):
        b, n = context.shape[:2]
        ages = [i for i in (15, 7, 2, 0) if i < n]
        past = delta[:, -(n+HORIZON-1):-HORIZON].deg2rad()
        heading = F.pad(-past.flip(1).cumsum(1).flip(1), (0, 0, 0, 1))
        slots = [n-1-i for i in ages]
        angle = heading[:, slots]
        age = angle.new_tensor(ages).view(1, -1, 1).expand(b, -1, -1)/16
        keys = self.tokens(context[:, slots], torch.cat((angle.sin(), angle.cos(), age), -1))
        key, value = self.memory(keys).chunk(2, -1)

        angle = delta[:, -HORIZON:].deg2rad().cumsum(1)
        time = torch.arange(1, HORIZON+1, device=angle.device).view(1, -1, 1).expand(b, -1, -1)/HORIZON
        controls = torch.cat((angle.sin(), angle.cos(), velocity, velocity.cumsum(1)/HORIZON, time), -1)
        prev = torch.cat((context[:, -1:], filtered[:, :-1]), 1)
        images = torch.cat((raw, filtered, prev), 2)
        query = self.query(self.tokens(images, controls))

        def heads(x):
            return x.reshape(b, -1, 2, 32).transpose(1, 2)

        read = F.scaled_dot_product_attention(heads(query), heads(key), heads(value))
        features = read.transpose(1, 2).reshape(b*HORIZON, 8, 14, 64).permute(0, 3, 1, 2)
        x = torch.cat((images.flatten(0, 1), F.pixel_shuffle(features, 2)), 1)
        out = self.decode(x).float().unflatten(0, (b, HORIZON))
        correction, gain = out.split((4, 1), dim=2)
        # Zero motion must restore V7 exactly. Limit changes on nearly stationary clips.
        travel = velocity.norm(dim=-1).cumsum(1)[..., None, None, None]
        weight = 1 - torch.exp(-1.5*travel)
        return filtered + weight * (.55*correction.tanh() + .25*gain.tanh()*(filtered-smooth(filtered)))

    def objective(self, b):
        context = b["context"].float()
        pred = self(b["raw"].float(), b["filtered"].float(), b["velocity"].float(), b["delta"].float(), context)
        truth = b["target"].float()

        def statistics(z):
            def energy(x):
                return (F.avg_pool2d(x.flatten(0, 1).square().mean(1, keepdim=True), 4) + 1e-6).sqrt()
            change = torch.cat((context[:, -1:], z), 1).diff(dim=1)
            return change, energy(change), energy(z-smooth(z))

        dp, mp, hp = statistics(pred)
        dt, mt, ht = statistics(truth)
        return (F.l1_loss(pred, truth) + .25*F.l1_loss(dp, dt)
                + .45*F.l1_loss(mp, mt) + .6*F.l1_loss(hp, ht))


POST_FILTERS = {"video_v11": MotionGate, "video_v12": HistoryDetail}


class VideoV11(VideoV8):
    def __init__(self, saved):
        super().__init__(saved["v10"])
        self.requires_grad_(False)
        self.gate = POST_FILTERS[saved["model_kind"]]().cuda()
        self.gate.load_state_dict(saved["ema"])

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        filtered, inputs, velocity = self.forecast(batch, noise, strength)
        raw = self.mixer.spatial(*inputs)
        if self.zero_motion:
            velocity = torch.zeros_like(velocity)
        elif self.reverse_motion:
            velocity = -velocity
        return self.gate(raw, filtered, velocity, inputs[3], batch["context"].cuda().float()).flatten(0, 1)
