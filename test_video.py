"""GPU smoke checks for the cached video checkpoint and validation data."""
import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from video_model import CONTEXT, HORIZON, VideoModel


@torch.inference_mode()
def check_video():
    data = CS2Windows("val", horizon=HORIZON)
    extended = []
    for i in torch.linspace(0, len(data) - 1, 64).long().tolist():
        short = data[i]
        long = data.window(i, extra_context=CONTEXT-data.context)
        assert long["key"] == short["key"]
        for key in ("context", "target", "tick", "delta", "buttons", "weapon"):
            assert (long[key][-len(short[key]):] == short[key]).all(), key
        if len(long["context"]) == CONTEXT:
            extended.append(long)
    assert extended and len(data.window(0, extra_context=4)["context"]) == data.context
    batch = default_collate(extended[:2])
    saved = torch.load(ROOT / "checkpoints/video.pt", map_location="cpu", weights_only=True)
    model = VideoModel(saved).eval()
    noise = torch.randn(batch["target"].flatten(0, 1).shape, device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(17))
    # Inference must work without any recorded future images or poses.
    inputs = {k: batch[k] for k in ("context", "delta", "buttons", "weapon")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = model.sample(batch, noise)
        assert torch.isfinite(original).all()
        torch.testing.assert_close(model.sample(inputs, noise), original)
        changed = dict(inputs, delta=inputs["delta"].clone())
        changed["delta"][:, -1, 0] += 60
        altered = model.sample(changed, noise).unflatten(0, (2, HORIZON))
        original = original.unflatten(0, (2, HORIZON))
        torch.testing.assert_close(altered[:, :-1], original[:, :-1])
        assert (altered[:, -1] - original[:, -1]).abs().mean() > 1e-4
        later_noise = noise.clone()
        later_noise[HORIZON-1::HORIZON].neg_()
        altered = model.sample(inputs, later_noise).unflatten(0, (2, HORIZON))
        torch.testing.assert_close(altered[:, :-1], original[:, :-1])
    print(f"Passed alignment, boundary, target independence and causality checks at step {saved['step']}")


if __name__ == "__main__":
    check_video()
