"""Learn how much temporal filtering to retain under predicted translation."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v4 import HORIZON
from video_v8 import VideoV8


class MotionGate(nn.Module):
    """A bounded interpolation between two predictions for the same frame."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 1, 1))

    def forward(self, raw, filtered, velocity, delta, last):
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
        last = b["last"].float()
        pred = self(b["raw"].float(), b["filtered"].float(), b["velocity"].float(), b["delta"].float(), last)
        truth = b["target"].float()

        def change(x):
            return torch.cat((last, x), 1).diff(dim=1).flatten(0, 1)

        def magnitude(d):
            return (F.avg_pool2d(d.square().mean(1, keepdim=True), 4) + 1e-6).sqrt()

        dp, dt = change(pred), change(truth)
        return (F.l1_loss(pred, truth) + .2 * F.l1_loss(dp, dt)
                + .55 * F.l1_loss(magnitude(dp), magnitude(dt)))


class VideoV11(VideoV8):
    def __init__(self, saved):
        super().__init__(saved["v10"])
        self.requires_grad_(False)
        self.gate = MotionGate().cuda()
        self.gate.load_state_dict(saved["ema"])

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        filtered, inputs, velocity = self.forecast(batch, noise, strength)
        raw = self.mixer.spatial(*inputs)
        if self.zero_motion:
            velocity = torch.zeros_like(velocity)
        elif self.reverse_motion:
            velocity = -velocity
        return self.gate(raw, filtered, velocity, inputs[3], inputs[2]).flatten(0, 1)
