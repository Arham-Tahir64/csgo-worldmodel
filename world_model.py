"""One-step, action-conditioned predictor for the cached CS2 latents."""
import torch
from torch import nn
from torch.nn import functional as F


class ActionBlock(nn.Module):
    """Use the action to scale and shift features at every spatial position."""

    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, channels, affine=False)
        self.modulation = nn.Linear(64, 2 * channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x, action):
        features = self.norm(self.conv1(x))
        scale, shift = self.modulation(action)[:, :, None, None].chunk(2, dim=1)
        return x + self.conv2(F.silu(features * (1 + scale) + shift))


class LatentPredictor(nn.Module):
    """Predict one scaled latent from four observed latents and the next action."""

    def __init__(self):
        super().__init__()
        # Degrees per 8-fps interval, scaled by the Tiny training split's std.
        self.register_buffer("angle_scale", torch.tensor([13.16635, 2.23525]))
        self.weapon = nn.Embedding(527, 8, padding_idx=0)  # 0=no event, 526=unknown
        self.action = nn.Sequential(nn.Linear(22, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(16, 48, 3, padding=1)
        self.detail = ActionBlock(48)
        self.down = nn.Conv2d(48, 96, 3, stride=2, padding=1)
        self.coarse = nn.ModuleList([ActionBlock(96), ActionBlock(96, dilation=2)])
        self.merge = nn.Conv2d(96 + 48, 48, 3, padding=1)
        self.refine = ActionBlock(48)
        self.head = nn.Conv2d(48, 4, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, context, delta, buttons, weapon):
        """Inputs [B,4,4,16,28], [B,2], [B,12], [B]. Output [B,4,16,28]."""
        context = context.to(self.stem.weight.dtype)
        weapon = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        controls = torch.cat((delta.to(context.dtype) / self.angle_scale,
                              buttons.to(context.dtype), self.weapon(weapon)), dim=1)
        action = self.action(controls)
        detail = self.detail(self.stem(context.flatten(1, 2)), action)
        coarse = self.down(detail)
        for block in self.coarse:
            coarse = block(coarse, action)
        up = F.interpolate(coarse, size=detail.shape[-2:], mode="nearest")
        merged = self.merge(torch.cat((detail, up), dim=1))
        return context[:, -1] + self.head(self.refine(merged, action))
