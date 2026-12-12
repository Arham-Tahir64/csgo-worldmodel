"""Spatial recurrent state-space model; observations and dynamics meet only in the posterior."""
import torch
from torch import nn
from torch.nn import functional as F


class SpatialDreamer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weapon = nn.Embedding(527, 8, padding_idx=0)
        self.register_buffer("angle_scale", torch.tensor([13.16635, 2.23525]))
        self.control = nn.Sequential(nn.Linear(22, 32), nn.LayerNorm(32), nn.SiLU())
        self.encoder = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(16, 48, 3, padding=1),
                                     nn.GroupNorm(4, 48), nn.SiLU())
        self.gates = nn.Conv2d(128, 64, 3, padding=1)
        self.proposal = nn.Conv2d(128, 32, 3, padding=1)
        self.prior = nn.Conv2d(32, 64, 1)
        self.posterior = nn.Sequential(nn.Conv2d(80, 64, 1), nn.SiLU(), nn.Conv2d(64, 64, 1))
        self.decoder = nn.Sequential(nn.Conv2d(96, 64, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(64, 16, 3, padding=1), nn.PixelShuffle(2))

    def actions(self, delta, buttons, weapon):
        ids = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        return self.control(torch.cat((delta / self.angle_scale, buttons.float(), self.weapon(ids)), -1))

    def advance(self, h, z, action):
        a = action[:, :, None, None].expand(-1, -1, *h.shape[-2:])
        inputs = torch.cat((z, a), 1)
        reset, update = self.gates(torch.cat((inputs, h), 1)).sigmoid().chunk(2, 1)
        candidate = self.proposal(torch.cat((inputs, h * reset), 1)).tanh()
        return torch.lerp(h, candidate, update)

    def probabilities(self, logits):
        return .99 * logits.unflatten(1, (4, 16)).softmax(2) + .01 / 16

    def code(self, probs, *, sample):
        if sample:
            index = (probs.detach() / torch.empty_like(probs).exponential_()).argmax(2, keepdim=True)
        else:
            index = probs.argmax(2, keepdim=True)
        hard = torch.zeros_like(probs).scatter_(2, index, 1)
        return (hard + (probs - probs.detach())).flatten(1, 2)

    def observe(self, frames, actions, *, sample=None):
        if sample is None:
            sample = self.training
        enc = self.encoder(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
        h = enc.new_zeros(len(frames), 32, *enc.shape[-2:])
        states, priors, posteriors = [], [], []
        for t, observation in enumerate(enc.unbind(1)):
            if t:
                h = self.advance(h, z, actions[:, t-1])
            p = self.probabilities(self.prior(h))
            q = self.probabilities(self.posterior(torch.cat((h, observation), 1)))
            z = self.code(q, sample=sample)
            states.append(torch.cat((h, z), 1))
            priors.append(p)
            posteriors.append(q)
        return torch.stack(states, 1), torch.stack(priors, 1), torch.stack(posteriors, 1), h, z

    def training_loss(self, frames, actions, *, rollout_weight=0.0, detail_weight=0.0, context_length=4):
        states, p, q, _, _ = self.observe(frames, actions)
        recon = self.decoder(states.flatten(0, 1)).reshape_as(frames)
        def kl(q, p):
            return (q * (q.log() - p.log())).sum((2, 3)).clamp_min(1).mean()
        loss = F.mse_loss(recon, frames) + .01 * kl(q.detach(), p) + .002 * kl(q, p.detach())
        if rollout_weight:
            # Match inference: only real context frames enter this second pass.
            future = self.imagine(frames[:, :context_length], actions)
            target = frames[:, context_length:]
            loss = loss + rollout_weight * F.l1_loss(future, target)
            if detail_weight:
                # Compare local latent variation in corresponding 4x4 neighborhoods.
                def contrast(sequence):
                    x = sequence.flatten(0, 1)
                    variance = F.avg_pool2d(x.square(), 4) - F.avg_pool2d(x, 4).square()
                    return (variance.clamp_min(0) + 1e-5).sqrt()
                loss = loss + detail_weight * F.l1_loss(contrast(future), contrast(target))
        return loss

    def imagine_states(self, context, actions):
        _, _, _, h, z = self.observe(context, actions[:, :context.size(1)-1], sample=False)
        states = []
        for action in actions[:, context.size(1)-1:].unbind(1):
            h = self.advance(h, z, action)
            z = self.code(self.probabilities(self.prior(h)), sample=False)
            states.append(torch.cat((h, z), 1))
        return torch.stack(states, 1)

    def imagine(self, context, actions):
        states = self.imagine_states(context, actions)
        return self.decoder(states.flatten(0, 1)).unflatten(0, states.shape[:2])
