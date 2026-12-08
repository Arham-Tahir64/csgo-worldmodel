"""One-step RGB prediction with camera reprojection and learned local motion."""
import torch
from torch import nn
from torch.nn import functional as F


class MotionPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(128), torch.arange(224), indexing="ij")
        self.register_buffer("grid", torch.stack(((x + .5) / 112 - 1, (y + .5) / 64 - 1), -1))
        self.weapon = nn.Embedding(527, 8, padding_idx=0)
        self.features = nn.Sequential(nn.Conv2d(36, 48, 5, padding=2), nn.SiLU(),
                                      nn.Conv2d(48, 64, 3, padding=2, dilation=2), nn.SiLU(),
                                      nn.Conv2d(64, 48, 3, padding=4, dilation=4), nn.SiLU())
        self.head = nn.Conv2d(48, 6, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, context, delta, buttons, weapon):
        # RGB context [B,4,3,128,224] in [0,1]. All controls precede the target.
        small = F.avg_pool2d(context.flatten(1, 2), 4)
        coords = self.grid[None].expand(len(context), -1, -1, -1)
        location = F.avg_pool2d(coords.permute(0, 3, 1, 2), 4)
        angles = delta / delta.new_tensor([13.16635, 2.23525])
        ids = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        action = torch.cat((angles, buttons.float(), self.weapon(ids)), 1)
        features = self.features(torch.cat((small, location, action[:, :, None, None].expand(
            -1, -1, *small.shape[-2:])), 1))
        flow_x, flow_y, camera_weight, red, green, blue = F.interpolate(
            self.head(features), size=(128, 224), mode="bilinear", align_corners=False).unbind(1)

        # Back-project a target ray into the previous camera. Approximate unzoomed
        # focal length, allowing the network to adapt for zoom, parallax and viewmodel motion.
        yaw, pitch = delta.deg2rad().unbind(1)
        yaw, pitch = yaw[:, None, None], pitch[:, None, None]
        x, y = coords.unbind(-1)
        ray_x, ray_y = x * (4 / 3), y * .75
        depth = pitch.cos() - ray_y * pitch.sin()
        old_z = (depth * yaw.cos() + ray_x * yaw.sin()).clamp_min(.05)
        old_x = (ray_x * yaw.cos() - depth * yaw.sin()) / old_z / (4 / 3)
        old_y = (ray_y * pitch.cos() + pitch.sin()) / old_z / .75
        weight = (camera_weight + 3).sigmoid()
        grid = torch.stack((x + weight * (old_x - x) + .25 * flow_x.tanh(),
                            y + weight * (old_y - y) + .25 * flow_y.tanh()), -1)
        warped = F.grid_sample(context[:, -1], grid, padding_mode="border", align_corners=False)
        correction = torch.stack((red, green, blue), 1).tanh()
        return (warped + .25 * correction).clamp(0, 1)
