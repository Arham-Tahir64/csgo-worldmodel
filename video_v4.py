"""Causal latent refinement of a frozen V3 forecast. No image resampling."""
import torch
from torch import nn
from torch.nn import functional as F

from video_model import HORIZON, CONTEXT
from video_v3 import VideoV3

HISTORY = 16
SCALE = 32.0  # game units per 125 ms, used for numerical conditioning


def recent(batch):
    """The frozen model must always get its original eight observations and aligned controls."""
    return dict(context=batch["context"][:, -CONTEXT:], **{
        k: batch[k][:, -(CONTEXT + HORIZON - 1):] for k in ("delta", "buttons", "weapon")})


def movement_target(poses):
    """Training labels only. Express each 125 ms displacement in the last observed camera basis."""
    last = poses[:, -HORIZON-1:, :].float()
    yaw = last[:, :1, 3].deg2rad()
    dx, dy, dz = last[:, :, :3].diff(dim=1).unbind(-1)
    return torch.stack((dx*yaw.cos() + dy*yaw.sin(), dy*yaw.cos() - dx*yaw.sin(), dz), -1) / SCALE


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(128, 128, 3, dilation=dilation)
        self.norm = nn.LayerNorm(128)

    def forward(self, x):
        left = F.pad(self.norm(x).transpose(1, 2), (self.pad, 0))
        return x + F.silu(self.conv(left).transpose(1, 2))


class MovementMemory(nn.Module):
    """Compress each observation to 28 patches. Predict velocity and condition detail on its integral."""
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(64, 128)
        self.history_position = nn.Parameter(torch.randn(1, HISTORY, 28, 128) * .02)
        self.orientation = nn.Linear(4, 128)
        self.motion = nn.Sequential(nn.Linear(128+20, 128),
                                    *(CausalBlock(d) for d in (1, 2, 4, 8)), nn.LayerNorm(128))
        self.velocity = nn.Linear(128, 3)

    def observe(self, context, delta, buttons):
        b, n = context.shape[:2]
        patches = F.pixel_unshuffle(context.flatten(0, 1), 4).flatten(2).transpose(1, 2)
        visual = self.patch(patches).reshape(b, n, 28, 128)
        # Relative heading is zero at the last observation. No future edge enters memory.
        angles = delta.deg2rad()
        past = -angles[:, :n-1].flip(1).cumsum(1).flip(1)
        headings = torch.cat((past, angles[:, n-1:].cumsum(1)), 1)
        phase = torch.cat((headings.sin(), headings.cos()), -1)
        memory = visual + self.history_position[:, -n:] + self.orientation(
            F.pad(phase[:, :n-1], (0, 0, 0, 1), value=0.)).unsqueeze(2)
        # One visual input per edge. Future edges only have access to the final observation.
        pooled = visual.mean(2)
        observed = torch.cat((pooled[:, :-1], pooled[:, -1:].expand(-1, HORIZON, -1)), 1)
        x = torch.cat((observed, buttons.float(), phase, angles.sin(), angles.cos()), -1)
        hidden = self.motion(x)[:, -HORIZON:]
        velocity = self.velocity(hidden).float()
        return memory.flatten(1, 2), hidden, velocity


class Refinement(MovementMemory):
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(128+9, 128)
        self.query = nn.Linear(32, 128)
        self.position = nn.Parameter(torch.randn(1, HORIZON, 112, 128) * .02)
        self.read = nn.MultiheadAttention(128, 4, batch_first=True)
        self.local = nn.Sequential(nn.Conv2d(32+8, 96, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(96, 96, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(96, 4, 3, padding=1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def encode(self, context, delta, buttons):
        memory, hidden, velocity = self.observe(context, delta, buttons)
        acceleration = F.pad(velocity.diff(dim=1), (0, 0, 1, 0))
        trajectory = torch.cat((velocity, velocity.cumsum(1) / HORIZON, acceleration), -1)
        controls = self.condition(torch.cat((hidden, trajectory), -1))
        return memory, controls, velocity

    def forward(self, context, delta, buttons, forecast):
        memory, controls, velocity = self.encode(context, delta, buttons)
        b, t = forecast.shape[:2]
        last = context[:, -1:].expand(-1, t, -1, -1, -1)
        images = torch.cat((forecast, last), 2).flatten(0, 1)
        tiles = F.pixel_unshuffle(images, 2).flatten(2).transpose(1, 2)
        q = self.query(tiles).reshape(b, t, 112, 128) + self.position + controls.unsqueeze(2)
        attended = self.read(q.flatten(1, 2), memory, memory, need_weights=False)[0]
        spatial = (q + attended.reshape_as(q)).reshape(b*t, 8, 14, 128).permute(0, 3, 1, 2)
        features = torch.cat((F.pixel_shuffle(spatial, 2), images), 1)
        residual = self.local(features).reshape_as(forecast)
        return forecast + .45 * residual.tanh(), velocity


class VideoV4(nn.Module):
    def __init__(self, saved):
        super().__init__()
        self.parent = VideoV3(saved["parent"]).eval().requires_grad_(False)
        self.refiner = Refinement().cuda()
        self.refiner.load_state_dict(saved["ema"])

    @torch.no_grad()
    def baseline(self, batch, noise, strength=.75):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.parent.sample(recent(batch), noise, strength)

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        forecast = self.baseline(batch, noise, strength)
        prediction, _ = self.refiner(batch["context"].cuda().float(), batch["delta"].cuda().float(),
                                     batch["buttons"].cuda(), forecast.reshape(-1, HORIZON, 4, 16, 28))
        return prediction.flatten(0, 1)
