"""Test the lifetime of encoded observation features under camera motion."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v20 import ContinuousWorld


class SceneMemory(ContinuousWorld):
    """Equal capacity controls differ only in the source of the memory keys and values."""
    def __init__(self, keep_observation):
        super().__init__()
        self.keep_observation = keep_observation
        self.view = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 192))
        self.loc = nn.Parameter(torch.randn(1, 112, 96)*.1)
        self.to_key = nn.Linear(128, 96)
        self.to_value = nn.Linear(128, 96)
        self.query = nn.Linear(128, 96)
        self.key_norm = nn.LayerNorm(96)
        self.query_norm = nn.LayerNorm(96)
        self.read = nn.Sequential(nn.Linear(96, 256), nn.SiLU(), nn.Linear(256, 512))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def memory_controls(self, delta):
        angles = torch.cat((delta, delta.cumsum(1)), -1).deg2rad()
        return self.view(torch.cat((angles.sin(), angles.cos()), -1))

    def recall(self, x, state, observed, control):
        # Static token order. No flow field, offsets, or sampling grid.
        bank = observed if self.keep_observation else state
        tokens = F.pixel_unshuffle(bank, 2).flatten(2).transpose(1, 2)
        content = F.avg_pool2d(x, 2).flatten(2).transpose(1, 2)
        gain, bias = control[:, None].chunk(2, -1)
        key = self.key_norm(self.to_key(tokens)+self.loc)
        query = self.query_norm((self.query(content)+self.loc)*(1+gain.tanh())+bias)
        value = self.to_value(tokens)

        def heads(a):
            return a.to(value.dtype).unflatten(2, (3, 32)).transpose(1, 2).contiguous()

        features = F.scaled_dot_product_attention(heads(query), heads(key), heads(value))
        out = self.read(features.transpose(1, 2).flatten(2)).transpose(1, 2)
        return x+F.pixel_shuffle(out.reshape(len(x), 512, 8, 14), 2)
