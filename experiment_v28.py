"""Restore V25 appearance supervision while training V27 movement."""
import torch
from torch.nn import functional as F

from experiment_v25 import Appearance
from experiment_v27 import run
from motion_v27 import sequence_loss


class Joint(Appearance):
    def objective(self, net, b, target, frame):
        pred, state, initial = net.rollout(**b)
        forecast = net.forecast_loss(b, target, False, pred, state, initial)
        motion = sequence_loss(pred, target, b["context"][:, -1:].float())
        with torch.no_grad():
            real = self.describe(target[0].index_select(0, frame))
        fake = self.describe(pred[0].index_select(0, frame))
        appearance = sum(F.l1_loss(p, y) for p, y in zip(fake, real))
        return forecast+motion+.35*appearance


if __name__ == "__main__":
    run(28, {"joint": None}, training_loss=lambda: Joint().objective)
