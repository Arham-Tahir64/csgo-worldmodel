"""Distill V25's quiet-region changes alongside V30's turn-focused objective."""
import torch

from correspondence import action_objective
from experiment_v25 import build
from experiment_v27 import BASE, run
from experiment_v29 import actions_only
from experiment_v30 import PARENT


def steady():
    def frozen(path):
        return build(torch.load(path, weights_only=True, map_location="cpu")).cuda().eval().requires_grad_(False)

    reference, still = frozen(PARENT), frozen(BASE)

    def loss(net, b, target, frame):
        return action_objective(net, b, target, relations=True, reference=reference, steady=still)
    return loss


if __name__ == "__main__":
    run(31, {"steady": None}, training_loss=steady, base=PARENT, factory=actions_only)
