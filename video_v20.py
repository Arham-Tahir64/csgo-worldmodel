"""Continuous spatial recurrence on the native latent grid. No resampling."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout):
    return nn.Conv2d(cin, cout, 3, padding=1)


class ContinuousWorld(nn.Module):
    """State consists of 32 appearance and 64 memory channels per site."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([13.16635, 2.23525]))
        self.item = nn.Embedding(527, 8)
        self.action = nn.Sequential(nn.Linear(24, 128), nn.SiLU(), nn.Linear(128, 352))
        self.encoder = nn.Sequential(conv(4, 32), nn.GroupNorm(4, 32), nn.SiLU(), conv(32, 32),
                                     nn.GroupNorm(4, 32))
        self.history = nn.Sequential(conv(128, 96), nn.SiLU(), conv(96, 64))
        self.local = nn.Sequential(conv(128, 128), nn.GroupNorm(8, 128))
        self.position = nn.Parameter(torch.randn(1, 128, 8, 14)*.1)
        self.qkv = nn.Conv2d(128, 192, 1)
        self.global_out = nn.Sequential(nn.Conv2d(64, 256, 1), nn.PixelShuffle(2))
        self.mix = nn.Sequential(conv(192, 128), nn.GroupNorm(8, 128), nn.SiLU(), conv(128, 192))
        self.readout = nn.Sequential(conv(32, 64), nn.SiLU(), conv(64, 4))

    def controls(self, delta, buttons, weapon):
        ids = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        d = delta/self.scale
        return self.action(torch.cat((d.asinh(), d.abs().asinh(), buttons.float(), self.item(ids)), -1))

    def attend(self, x):
        low = F.avg_pool2d(x, 2)+self.position
        qkv = self.qkv(low).reshape(len(x), 3, 4, 16, 112).transpose(-1, -2).contiguous()
        a = F.scaled_dot_product_attention(*qkv.unbind(1))
        return self.global_out(a.transpose(-1, -2).reshape(len(x), 64, 8, 14))

    def transition(self, x):
        return self.mix(torch.cat((x, self.attend(x)), 1)), None

    def memory_controls(self, delta):
        return None

    def prepare_memory(self, context, delta, buttons):
        return self.memory_controls(delta)

    def recall(self, x, state, observed, control):
        return x

    def condition_transition(self, x, gain, bias, state, observed, memory):
        x = F.silu(x*(1+gain.tanh())+bias)
        if memory is not None:
            x = self.recall(x, state, observed, memory)
        return x

    def rollout(self, context, delta, buttons, weapon, *, return_layout=False):
        if context.shape[1] != 4 or delta.shape[1] < 1:
            raise ValueError("Expected four observations followed by one or more control edges")
        batch = len(context)
        obs = self.encoder(context.float().flatten(0, 1)).reshape(batch, 128, 16, 28)
        state = torch.cat((obs[:, -32:], self.history(obs)), 1)
        prev = context[:, -1].float()
        frames, states, layouts = [], [], []
        memory = self.prepare_memory(context, delta, buttons)
        for t, control in enumerate(self.controls(delta, buttons, weapon).unbind(1)):
            gain, bias, gate = control[:, :, None, None].split((128, 128, 96), 1)
            x = self.local(torch.cat((state, self.encoder(prev)), 1))
            x = self.condition_transition(x, gain, bias, state[:, :32], obs[:, -32:],
                                          None if memory is None else memory[:, t])
            transition, layout = self.transition(x)
            if return_layout:
                layouts.append(layout)
            update, candidate = transition.chunk(2, 1)
            weight = (update+gate-1).sigmoid()
            state = state+weight*(candidate-state)
            appearance = state[:, :32]
            prev = self.readout(appearance).float()
            states.append(appearance)
            frames.append(prev)
        result = torch.stack(frames, 1), torch.stack(states, 1), obs[:, -32:]
        if return_layout:
            return (*result, torch.stack(layouts, 1))
        return result

    def forward(self, context, delta, buttons, weapon):
        return self.rollout(context, delta, buttons, weapon)[0]

    def objective(self, inputs, target, supervise):
        pred, state, initial = self.rollout(**inputs)
        return self.forecast_loss(inputs, target, supervise, pred, state, initial)

    def forecast_loss(self, inputs, target, supervise, pred, state, initial):
        err = pred-target
        low = F.avg_pool2d(err.flatten(0, 1), 2)
        def contrast(z):
            z = z.flatten(0, 1)
            var = F.avg_pool2d(z.square(), 4)-F.avg_pool2d(z, 4).square()
            return (var.clamp_min(0)+1e-5).sqrt()
        loss = (err.abs().mean()+.8*low.abs().mean()+.3*err[:, -1].abs().mean()
                +.2*err.diff(dim=1).abs().mean()+.25*F.l1_loss(contrast(pred), contrast(target)))
        # Both arms learn the observation code from reconstruction. Teacher targets never enter rollout.
        loss = loss+.4*F.l1_loss(self.readout(initial), inputs["context"][:, -1].float())
        if supervise:
            def selected(z):
                return torch.cat([z[:, t] for t in (1, 3, 7)])
            with torch.no_grad():
                teacher = self.encoder(selected(target))
            loss = loss+.2*F.l1_loss(selected(state), teacher)
        return loss
