"""Train on motion over the complete unroll without resampling predicted frames."""
import torch
from torch.nn import functional as F


def sequence_loss(pred, target, anchor):
    """Compare signed temporal changes and their magnitude. Include the first transition."""
    def changes(z):
        z = torch.cat((anchor, z), dim=1)
        return z.diff(dim=1)

    p, t = changes(pred), changes(target)
    # Absolute change in corresponding regions makes adding noise everywhere costly.
    def regions(d):
        return F.avg_pool2d(d.flatten(0, 1).abs().mean(1, keepdim=True), 4)

    energy = F.l1_loss(regions(p), regions(t))
    # Average per step so that the largest turn cannot explain the whole sequence.
    def disagreement(a, b):
        num = (a-b).square().mean((2, 3, 4))
        den = (a.square()+b.square()).mean((2, 3, 4))
        return (num/(den+.02)).mean()

    def low(x):
        return F.avg_pool2d(x.flatten(0, 1), 2).unflatten(0, x.shape[:2])

    direction = .5*(disagreement(p, t)+disagreement(low(p), low(t)))
    # Consecutive transitions can be small even when their accumulated effect is large.
    progress = disagreement(low(pred-anchor), low(target-anchor))
    return .65*energy+.25*direction+.12*progress


def objective(net, b, target, frame):
    pred, state, initial = net.rollout(**b)
    base = net.forecast_loss(b, target, False, pred, state, initial)
    return base+sequence_loss(pred, target, b["context"][:, -1:].float())
