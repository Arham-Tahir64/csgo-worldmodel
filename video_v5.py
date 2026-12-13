"""Learn a bounded local blend of V3 and V4 with separate detail and layout weights."""
import torch
from torch import nn
from torch.nn import functional as F

from video_model import HORIZON
from video_v4 import VideoV4


def smooth(z):
    return F.avg_pool2d(z.flatten(0, 1), 3, 1, 1, count_include_pad=False).reshape_as(z)


class DetailMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 3, 1))

    def forward(self, source, refined, last, delta, velocity):
        turns = delta[:, -HORIZON:].float()
        cumulative = turns.cumsum(1)
        # A camera turn makes the old view and V4's smoothed estimate less reliable.
        # As speed increases, the maximum correction approaches 10% in each band.
        speed = turns.norm(dim=-1)
        excursion = cumulative.norm(dim=-1)
        confidence = .1 + .9 * torch.exp(-speed/4 - excursion/12)
        controls = torch.cat((velocity, velocity.cumsum(1)/HORIZON, turns/30,
                              cumulative.deg2rad().sin(), cumulative.deg2rad().cos()), -1)
        fields = controls[..., None, None].expand(-1, -1, -1, *source.shape[-2:])
        x = torch.cat((source, refined, last.expand_as(source), fields), 2)
        weights = self.net(x.flatten(0, 1)).float().sigmoid().unflatten(0, source.shape[:2])
        layout, detail, gain = weights.split(1, dim=2)
        change = refined - source
        low = smooth(change)
        mixed = source + confidence[..., None, None, None] * (layout * low + detail * (change - low))
        # Boost local detail independently of the coarse scene correction.
        return mixed + .3 * gain * (mixed - smooth(mixed))


class TemporalMixer(nn.Module):
    """V6 learns how much preceding detail to retain at the same spatial location."""
    def __init__(self, bounded=False):
        super().__init__()
        self.bounded = bounded
        self.spatial = DetailMixer().requires_grad_(False)
        self.filter = nn.Sequential(nn.Conv2d(24, 48, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(48, 3, 1))

    def forward(self, source, refined, last, delta, velocity):
        current = self.spatial(source, refined, last, delta, velocity)
        previous = torch.cat((last, current[:, :-1]), 1)
        turn = delta[:, -HORIZON:].float()
        distance = velocity.cumsum(1)
        excursion = turn.cumsum(1)
        speed = turn.norm(dim=-1, keepdim=True)
        angle = excursion.norm(dim=-1, keepdim=True)
        controls = torch.cat((velocity, distance/HORIZON, turn/10, excursion/90, speed/10, angle/90), -1)
        fields = controls[..., None, None].expand(-1, -1, -1, *source.shape[-2:])
        x = torch.cat((current, previous, last.expand_as(current), fields), 2)
        gates = self.filter(x.flatten(0, 1)).float().sigmoid().unflatten(0, source.shape[:2])
        short, anchor, gain = gates.split(1, 2)
        # Disable reuse through turns. Never reindex pixels or look at later predictions.
        stable = torch.exp(-speed / 3)[..., None, None]
        near = torch.exp(-angle / 3 - distance.norm(dim=-1, keepdim=True) / 2)[..., None, None]
        if self.bounded:
            # V7 restricts the older estimate more strongly when the camera translates.
            travel = velocity.norm(dim=-1, keepdim=True)[..., None, None]
            reuse = .36 * stable / (1 + .65 * travel)
            correction = stable * (.15 * gain - .015)
        else:
            reuse = .45 * stable
            correction = stable * (.22 * gain - .1)
        mix = torch.lerp(current, previous, reuse * short)
        mix = torch.lerp(mix, last, .85 * stable * near * anchor)
        return mix + correction * (mix - smooth(mix))


class VideoV5(VideoV4):
    def __init__(self, saved):
        super().__init__(saved["v4"])
        self.refiner.requires_grad_(False)
        kind = saved["model_kind"]
        self.mixer = (DetailMixer() if kind == "video_v5" else TemporalMixer(bounded=kind == "video_v7")).cuda()
        self.mixer.load_state_dict(saved["ema"])

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        source = self.baseline(batch, noise, strength).reshape(-1, HORIZON, 4, 16, 28)
        ctx, delta = batch["context"].cuda().float(), batch["delta"].cuda().float()
        refined, velocity = self.refiner(ctx, delta, batch["buttons"].cuda(), source)
        return self.mixer(source, refined, ctx[:, -1:], delta, velocity).flatten(0, 1)
