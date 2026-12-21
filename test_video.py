"""GPU smoke checks for the cached video checkpoint and validation data."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from video_model import CONTEXT, HORIZON
from video_v3 import LONG_VIDEO, VideoV3, paired_inputs, ranking_loss, video_comparison, evaluation_window
from video_v4 import HISTORY, Refinement, movement_target


def check_v3(saved, model, baseline, batch, noise):
    # A fresh upgrade must start at the exact V2 prediction.
    fresh = VideoV3(saved["parent"]).eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.testing.assert_close(fresh.sample(batch, noise), baseline(batch, noise, .75))
    assert not any(p.requires_grad for p in model.decoder.parameters())
    for module in (model.world.posterior, model.world.encoder, model.world.decoder):
        assert not any(p.requires_grad for p in module.parameters())
    for name in ("prior", "control", "proposal", "gates"):
        key = name + (".0.weight" if name == "control" else ".weight")
        assert not torch.equal(saved["train_world"][key], saved["parent"]["world"][key])
    assert model.adapter.camera.query.weight.abs().sum() > 0
    assert model.adapter.camera.key.weight.abs().sum() > 0
    pair = paired_inputs(batch, 2)
    assert set(pair) == {"context", "delta", "buttons", "weapon"}
    for key in pair:
        torch.testing.assert_close(pair[key][:2], batch[key])
        expected = batch[key].clone()
        if key == "delta":
            expected[:, -HORIZON:, 0].neg_()
        torch.testing.assert_close(pair[key][2:], expected)
    zeros = torch.zeros_like(batch["target"], dtype=torch.float32)
    yaw = torch.zeros(2, HORIZON)
    assert ranking_loss(zeros+1, zeros, zeros, yaw) == 0
    yaw[:, 0] = 45
    assert ranking_loss(zeros, zeros+1, zeros, yaw) < ranking_loss(zeros+1, zeros, zeros, yaw)

    def check_noise(_, args):
        recorded, reversed_yaw = args[0].chunk(2)
        torch.testing.assert_close(recorded, reversed_yaw, rtol=0, atol=0)

    with model.register_forward_pre_hook(check_noise), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.isfinite(model.contrast(batch))
    print("Passed V2 initialization, trainable dynamics, camera weights and paired ranking checks")


@torch.inference_mode()
def check_video(path=ROOT / "checkpoints/video.pt"):
    data = CS2Windows("val", horizon=HORIZON)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = HISTORY if saved["model_kind"] in LONG_VIDEO else CONTEXT
    extended = []
    for i in torch.linspace(0, len(data) - 1, 64).long().tolist():
        short = data[i]
        long = evaluation_window(data, i, saved)
        assert long["key"] == short["key"]
        for key in ("context", "target", "tick", "delta", "buttons", "weapon"):
            assert (long[key][-len(short[key]):] == short[key]).all(), key
        if len(long["context"]) == required:
            extended.append(long)
    assert extended and len(data.window(0, extra_context=4)["context"]) == data.context
    batch = default_collate(extended[:2])
    model, baseline, _, _ = video_comparison(saved)
    noise = torch.randn(batch["target"].flatten(0, 1).shape, device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(17))
    # Inference must work without any recorded future images or poses.
    inputs = {k: batch[k] for k in ("context", "delta", "buttons", "weapon")}
    if saved["model_kind"] == "video_v3":
        check_v3(saved, model, baseline, batch, noise)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = model.sample(batch, noise)
        if required == HISTORY:
            parent = baseline(inputs, noise, .75)
            context = inputs["context"].cuda().float()
            delta = inputs["delta"].cuda().float()
            buttons = inputs["buttons"].cuda()
            initial = Refinement().cuda()(context, delta, buttons, parent.reshape_as(batch["target"]))[0]
            torch.testing.assert_close(initial.flatten(0, 1), parent)
            assert not any(p.requires_grad for p in model.parent.parameters())
            assert (original-parent).abs().mean() > 1e-5
            pose = torch.zeros(1, 9, 5)
            pose[..., 3] = 90
            pose[..., 1] = torch.arange(9)*32
            torch.testing.assert_close(movement_target(pose)[0, 0], torch.tensor([1., 0., 0.]))
            memory = model.denoiser.memory if hasattr(model, "denoiser") else model.refiner
            v = memory.observe(context, delta, buttons)[-1]
            delta2 = delta.clone()
            delta2[:, -1, 0] += 90
            torch.testing.assert_close(v[:, :-1], memory.observe(context, delta2, buttons)[-1][:, :-1])
            if hasattr(model, "dynamics"):
                assert not any(p.requires_grad for p in model.denoiser.parameters())
                def disable_transition(_, args, output):
                    return args[1]
                if hasattr(model, "detail"):
                    raw = model.diffuse(inputs, noise, .75, model.recurrent_base)[0].flatten(0, 1)
                    assert (raw-original).abs().mean() > 1e-6
                    torch.testing.assert_close(F.avg_pool2d(original-raw, 2), torch.zeros_like(raw[:, :, ::2, ::2]),
                                               atol=1e-6, rtol=0)
                    with model.dynamics.register_forward_hook(disable_transition):
                        torch.testing.assert_close(model.forecast(inputs, noise, .75, model.recurrent_base)[0].flatten(0, 1), parent)
                    print("Passed V18 layout preservation and detail checks")
                else:
                    with ExitStack() as hooks:
                        if hasattr(model, "blend"):
                            assert not any(p.requires_grad for p in model.dynamics.parameters())
                            hooks.enter_context(model.blend.register_forward_hook(lambda _, args, output: args[1]))
                            assert (model.sample(inputs, noise)-original).abs().mean() > 1e-7
                        hooks.enter_context(model.dynamics.register_forward_hook(disable_transition))
                        torch.testing.assert_close(model.sample(inputs, noise), parent)
                def zero_velocity(_, args):
                    return (*args[:2], torch.zeros_like(args[2]), *args[3:])
                with model.dynamics.register_forward_pre_hook(zero_velocity):
                    assert (model.sample(inputs, noise)-original).abs().mean() > 1e-7
                print("Passed V10 recovery and recurrent motion checks")
            elif hasattr(model, "zero_motion"):
                model.zero_motion = True
                calls = []
                with model.denoiser.register_forward_hook(lambda *args: calls.append(1)):
                    neutral = model.sample(inputs, noise)
                assert len(calls) == 8 and (original-neutral).abs().mean() > 1e-6
                model.zero_motion = False
                if saved["model_kind"] != "video_v8":
                    torch.testing.assert_close(neutral, parent)
                    model.reverse_motion = True
                    assert (model.sample(inputs, noise)-original).abs().mean() > 1e-6
                    model.reverse_motion = False
                if saved["model_kind"] == "video_v12":
                    # Erase older observations only inside the new attention module.
                    def recent_only(_, args):
                        return (*args[:-1], args[-1][:, -1:])
                    with model.gate.register_forward_pre_hook(recent_only):
                        assert (model.sample(inputs, noise)-original).abs().mean() > 1e-6
                print("Passed per-step translation conditioning and ablation checks")
            print("Passed V3 initialization, frozen parent and movement tests")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video.pt")
    check_video(parser.parse_args().checkpoint)
