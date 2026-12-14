"""Training-only comparison of adjacent-frame similarities. No pixel or feature transport."""
import torch
from torch.nn import functional as F


def matches(x):
    # Each column is a long vector of features along the vertical axis.
    features = x.flatten(2, 3)
    features = F.normalize(features-features.mean(-1, keepdim=True), dim=2, eps=1e-4)
    return features[:, :-1].transpose(-2, -1) @ features[:, 1:]


def relation_loss(pred, real, weights=None):
    # Match forward and backward distributions over column pairs and over row pairs.
    # The score matrices are only used in a loss. They never index or mix image features.
    def divergence(a, b):
        p = F.log_softmax(a.float()*8, dim=-1)
        q = F.log_softmax(b.float()*8, dim=-1)
        score = (q.exp()*(q-p)).sum(-1).mean(-1)
        return score.mean() if weights is None else (score*weights).mean()
    loss = 0.
    for a, b in ((pred, real), (pred.transpose(-1, -2), real.transpose(-1, -2))):
        u, v = matches(a), matches(b)
        loss = loss+divergence(u, v)+divergence(u.transpose(-1, -2), v.transpose(-1, -2))
    return loss*.25


def action_objective(net, b, target, *, relations, reference=None, steady=None):
    from motion_v27 import sequence_loss
    pred, state, initial = net.rollout(**b)
    anchor = b["context"][:, -1:].float()
    loss = net.forecast_loss(b, target, False, pred, state, initial)+sequence_loss(pred, target, anchor)
    # Penalize excess change in regions that are quiet in the recorded sequence.
    def change(z):
        d = torch.cat((anchor, z), 1).diff(dim=1).abs().mean(2)
        return F.avg_pool2d(d, 2)
    p, t = change(pred), change(target)
    loss = loss+.8*((p-t).relu()*torch.exp(-5*t)).mean()
    weights = None
    if reference is not None:
        # Apply the correspondence loss on active turns. Retain V28 on quiet views.
        weights = (b["delta"][..., 0].abs()/12).clamp(max=1)
        with torch.no_grad():
            teacher = reference(**b)
        deviation = (pred-teacher).abs().mean((2, 3, 4))
        loss = loss+.35*((1-weights)*deviation).mean()
    if steady is not None:
        # Only training sees which target regions actually stayed still.
        with torch.no_grad():
            stable = steady(**b)
            quiet = torch.exp(-6*t)
        def temporal(z):
            return torch.cat((anchor, z), 1).diff(dim=1)
        err = (temporal(pred)-temporal(stable)).abs().mean(2)
        loss = loss+1.2*(quiet*F.avg_pool2d(err, 2)).mean()
    if not relations:
        return loss

    def features(z):
        obs = torch.cat((anchor, z), 1)
        return net.encoder(obs.flatten(0, 1)).unflatten(0, obs.shape[:2]).float()

    with torch.no_grad():
        real = features(target)
    return loss+.22*relation_loss(features(pred), real, weights)
