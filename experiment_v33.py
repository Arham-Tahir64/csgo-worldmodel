"""Replace V32's latent-gradient loss with gradients of predicted low-resolution luminance."""
import torch
from torch.nn import functional as F

from cache_v4 import digest
from experiment_v32 import BASE, run
from layout_proxy import PATH, gradients, proxy
from motion_v27 import sequence_loss
from video_v32 import initialize


def criterion(arm, *, protect=None):
    saved = torch.load(PATH, weights_only=True, map_location="cpu")
    assert saved["parent"] == digest(BASE)
    projector = proxy().eval().requires_grad_(False)
    projector.load_state_dict(saved["model"])

    def objective(net, x, y, frame):
        pred, state, initial = net.rollout(**x)
        loss = (net.forecast_loss(x, y, False, pred, state, initial)
                +sequence_loss(pred, y, x["context"][:, -1:].float()))
        with torch.autocast("cuda", enabled=False):
            a = gradients(projector(pred.flatten(0, 1)))
            t = gradients(projector(y.flatten(0, 1)))
            position = (1-F.cosine_similarity(a, t, dim=1)).mean()
        if protect is not None:
            loss = loss+protect(net, x, pred, a, t)
        return loss+.5*position

    return objective


if __name__ == "__main__":
    run(33, ("luminance",), initialize, None, make_loss=criterion)
