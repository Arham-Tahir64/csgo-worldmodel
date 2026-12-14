"""Action-conditioned scene features computed directly from the four real observations."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v20 import ContinuousWorld


class SceneWorld(ContinuousWorld):
    def __init__(self, prefix):
        super().__init__()
        self.requires_grad_(False)
        self.prefix = prefix
        self.scene = nn.Sequential(nn.Conv2d(16, 64, 4, stride=2, padding=1), nn.SiLU(),
                                   nn.Conv2d(64, 96, 4, stride=2, padding=1), nn.GroupNorm(8, 96))
        self.modulate = nn.Sequential(nn.Linear(33, 128), nn.SiLU(), nn.Linear(128, 192))
        self.spatial = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
                                     nn.Conv2d(96, 96, 3, padding=2, dilation=2), nn.SiLU(),
                                     nn.Conv2d(96, 32*16, 1), nn.PixelShuffle(4))
        self.inject = nn.Conv2d(32, 128, 1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def condition_scene(self, obs, inputs):
        gain, bias = self.modulate(inputs).chunk(2, -1)
        return obs[:, None]*(1+gain.tanh()[..., None, None])+bias[..., None, None]

    def prepare_memory(self, context, delta, buttons):
        # Each horizon reads the original history. Prefix statistics never see later controls.
        obs = self.scene(context.flatten(1, 2).float())
        b, t = delta.shape[:2]
        step = torch.arange(1, t+1, device=delta.device, dtype=torch.float32)[None, :, None]
        keys = buttons.float()
        d = delta.deg2rad()
        total = d.cumsum(1) if self.prefix else d
        duty = keys.cumsum(1)/step if self.prefix else keys
        a = torch.cat((d, total), -1)
        inputs = torch.cat((a.sin(), a.cos(), keys, duty, step.expand(b, -1, -1)/8), -1)
        z = self.condition_scene(obs, inputs)
        return self.spatial(F.silu(z.flatten(0, 1))).unflatten(0, (b, t))

    def recall(self, x, state, observed, control):
        return x+self.inject(control)


def initialize(saved, arm):
    net = SceneWorld(arm != "instant")
    if saved["model_kind"] == "video_v31":
        missing, unexpected = net.load_state_dict(saved["ema"], strict=False)
        assert not unexpected and set(missing) == {k for k, p in net.named_parameters() if p.requires_grad}
    else:
        assert saved["model_kind"] in ("video_v32", "video_v33") and saved["arm"] == arm
        net.load_state_dict(saved["ema"])
    return net


def spatial_loss(pred, target):
    def gradients(z):
        pooled = F.avg_pool2d(z.flatten(0, 1), 2)
        return torch.cat([pooled.diff(dim=d).flatten(1) for d in (-1, -2)], 1)
    a, t = gradients(pred), gradients(target)
    return (1-F.cosine_similarity(a, t, dim=1)).mean()
