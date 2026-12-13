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


class VideoV5(VideoV4):
    def __init__(self, saved):
        super().__init__(saved["v4"])
        self.refiner.requires_grad_(False)
        self.mixer = DetailMixer().cuda()
        self.mixer.load_state_dict(saved["ema"])

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        source = self.baseline(batch, noise, strength).reshape(-1, HORIZON, 4, 16, 28)
        ctx, delta = batch["context"].cuda().float(), batch["delta"].cuda().float()
        refined, velocity = self.refiner(ctx, delta, batch["buttons"].cuda(), source)
        return self.mixer(source, refined, ctx[:, -1:], delta, velocity).flatten(0, 1)
