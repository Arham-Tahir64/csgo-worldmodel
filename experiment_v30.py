"""Focus the V29 correlation loss on turns and protect the V28 forecast elsewhere."""
import torch

from correspondence import action_objective
from experiment_v25 import build
from experiment_v27 import run
from experiment_v29 import actions_only
from train_v20 import checkpoint

PARENT = checkpoint("joint", 27, 28)


def focused():
    teacher = build(torch.load(PARENT, weights_only=True, map_location="cpu")).cuda().eval().requires_grad_(False)

    def loss(net, b, target, frame):
        return action_objective(net, b, target, relations=True, reference=teacher)
    return loss


if __name__ == "__main__":
    run(30, {"focused": None}, training_loss=focused, base=PARENT, factory=actions_only)
