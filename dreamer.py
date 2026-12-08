"""Dreamer-style recurrent state-space model for sequences of cached CS2 observations."""
import torch
from torch import nn
from torch.nn import functional as F


class DreamerWorldModel(nn.Module):
    groups = 16
    classes = 16
    memory_size = 384

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(4, 32, 4, 2, 1), nn.SiLU(),
                                     nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Flatten(),
                                     nn.Linear(64 * 4 * 7, 256), nn.LayerNorm(256), nn.SiLU())
        self.weapon = nn.Embedding(527, 8, padding_idx=0)
        self.action = nn.Sequential(nn.Linear(22, 64), nn.LayerNorm(64), nn.SiLU())
        self.register_buffer("angle_scale", torch.tensor([13.16635, 2.23525]))
        codes = self.groups * self.classes
        self.memory = nn.GRUCell(codes + 64, self.memory_size)
        self.prior = nn.Sequential(nn.Linear(self.memory_size, 256), nn.LayerNorm(256),
                                   nn.SiLU(), nn.Linear(256, codes))
        self.posterior = nn.Sequential(nn.Linear(self.memory_size + 256, 256), nn.LayerNorm(256),
                                       nn.SiLU(), nn.Linear(256, codes))
        self.decoder = nn.Sequential(nn.Linear(self.memory_size + codes, 64 * 4 * 7),
                                     nn.Unflatten(1, (64, 4, 7)), nn.SiLU(),
                                     nn.ConvTranspose2d(64, 48, 4, 2, 1), nn.SiLU(),
                                     nn.ConvTranspose2d(48, 4, 4, 2, 1))

    def actions(self, delta, buttons, weapon):
        ids = torch.where((weapon >= 0) & (weapon <= 525), weapon, 526)
        return self.action(torch.cat((delta / self.angle_scale, buttons.float(), self.weapon(ids)), -1))

    def log_probs(self, logits):
        probs = logits.reshape(-1, self.groups, self.classes).softmax(-1)
        return (.99 * probs + .01 / self.classes).log()

    def code(self, log_probs):
        if self.training:
            one_hot = torch.distributions.OneHotCategoricalStraightThrough(logits=log_probs).rsample()
        else:
            one_hot = F.one_hot(log_probs.argmax(-1), self.classes).float()
        return one_hot.flatten(1)

    def observe(self, frames, actions):
        batch, length = frames.shape[:2]
        embeddings = self.encoder(frames.flatten(0, 1)).reshape(batch, length, -1)
        h = frames.new_zeros(batch, self.memory_size)
        states, priors, posteriors = [], [], []
        for t in range(length):
            if t:
                h = self.memory(torch.cat((z, actions[:, t-1]), -1), h)
            p = self.log_probs(self.prior(h))
            q = self.log_probs(self.posterior(torch.cat((h, embeddings[:, t]), -1)))
            z = self.code(q)
            states.append(torch.cat((h, z), -1))
            priors.append(p)
            posteriors.append(q)
        return torch.stack(states, 1), torch.stack(priors, 1), torch.stack(posteriors, 1), h, z

    def training_loss(self, frames, actions):
        states, prior, posterior, _, _ = self.observe(frames, actions)
        recon = self.decoder(states.flatten(0, 1)).reshape_as(frames)
        # Balance gradients to the dynamics and representation, with one free nat per step.
        def kl(q, p):
            return (q.exp() * (q - p)).sum((-2, -1)).clamp_min(1).mean()
        return (F.mse_loss(recon, frames) + .01 * kl(posterior.detach(), prior)
                + .002 * kl(posterior, prior.detach()))

    def imagine(self, context, actions):
        """Only context observations enter the posterior. Future edges advance the prior."""
        length = context.size(1)
        _, _, _, h, z = self.observe(context, actions[:, :length-1])
        states = []
        for action in actions[:, length-1:].unbind(1):
            h = self.memory(torch.cat((z, action), -1), h)
            z = self.code(self.log_probs(self.prior(h)))
            states.append(torch.cat((h, z), -1))
        features = torch.stack(states, 1)
        decoded = self.decoder(features.flatten(0, 1))
        return decoded.reshape(*features.shape[:2], *decoded.shape[1:])
