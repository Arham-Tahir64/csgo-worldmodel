"""Diagnostic only. Replace pooled latent values after forecasting, never during rollout."""
import torch
from torch.nn import functional as F

from screen import measure, validation
from test_dreamer_detail import load_vae
from train_v20 import checkpoint, ContinuousWorld, inputs


def coarse(z):
    return F.avg_pool2d(z.flatten(0, 1), 4).unflatten(0, z.shape[:2])


def centered(z):
    return z-z.mean((-2, -1), keepdim=True)


def lift(z):
    return z.repeat_interleave(4, -2).repeat_interleave(4, -1)


@torch.no_grad()
def audit():
    model = ContinuousWorld().cuda().eval()
    saved = torch.load(checkpoint("direct", 20), weights_only=True, map_location="cpu")
    assert saved["step"] == 25000
    model.load_state_dict(saved["ema"])

    def batches():
        for b in validation():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(**{k: v.cuda() for k, v in inputs(b).items()})
            # Separate spatial layout from the four frame-wide channel means.
            truth = b["target"].cuda().float()
            residual = coarse(truth-pred)
            spatial = pred+lift(centered(residual))
            torch.testing.assert_close(spatial.mean((-2, -1)), pred.mean((-2, -1)))
            torch.testing.assert_close(centered(coarse(spatial)), centered(coarse(truth)))
            yield b, {"V20": pred, "Oracle mean": pred+residual.mean((-2, -1), keepdim=True),
                      "Oracle spatial": spatial, "Oracle both": pred+lift(residual)}
    measure(load_vae(), batches(), "v24-diagnostic")


if __name__ == "__main__":
    audit()
