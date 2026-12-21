"""Frozen V15 validation ablation. Re-encode predicted coarse latents to update h only."""
import argparse
import json

import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from evaluate_video import errors, signed_motion
from test_dreamer_detail import OUT, decode, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import HORIZON, recent


def state_hook(world, batch, fraction):
    short = recent(batch)
    updated = None

    def replace_state(_, args):
        nonlocal updated
        noisy, sigma, base, state, *tail = args
        if updated is None:
            with torch.autocast("cuda", enabled=False):
                context = short["context"].cuda().float()
                actions = world.actions(*(short[k].cuda() for k in ("delta", "buttons", "weapon")))
                imagined = base.unflatten(0, (len(context), HORIZON))
                enc = world.encoder(imagined.flatten(0, 1)).unflatten(0, imagined.shape[:2])
                h, z = world.observe(context, actions[:, :context.size(1)-1], sample=False)[-2:]
                seq = []
                for t, observation in enumerate(enc.unbind(1)):
                    h = world.advance(h, z, actions[:, context.size(1)-1+t])
                    seq.append(h)
                    q = world.probabilities(world.posterior(torch.cat((h, observation), 1)))
                    z = world.code(q, sample=False)
                adjusted = torch.stack(seq, 1).flatten(0, 1)
                torch.testing.assert_close(adjusted[::HORIZON], state[::HORIZON, :32])
                updated = torch.cat((torch.lerp(state[:, :32], adjusted, fraction), state[:, 32:]), 1)
        return noisy, sigma, base, updated, *tail
    return replace_state


@torch.inference_mode()
def audit(fraction):
    saved = torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")
    model = video_comparison(saved)[0]
    vae = load_vae()
    data = CS2Windows("val", horizon=HORIZON)
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.split(8)])*255

    runs = []
    for seed in (17, 42):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        results = {"original": [], "adjusted": []}
        for start in range(0, len(indices), 4):
            windows = [evaluation_window(data, i, saved) for i in indices[start:start+4]]
            block = torch.randn(4, HORIZON, 4, 16, 28, device="cuda", generator=rng)
            for n in sorted({len(w["context"]) for w in windows}):
                ids = [i for i, w in enumerate(windows) if len(w["context"]) == n]
                batch = default_collate([windows[i] for i in ids])
                inputs = {k: batch[k] for k in ("context", "buttons", "delta", "weapon")}
                noise = block[ids].flatten(0, 1)
                target = pixels(batch["target"].cuda().flatten(0, 1)).unflatten(0, (-1, HORIZON))
                last = pixels(inputs["context"][:, -1].cuda())[:, None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    original = model.sample(inputs, noise)
                    with model.parent.register_forward_pre_hook(state_hook(model.parent.world, inputs, fraction)):
                        adjusted = model.sample(inputs, noise)
                for label, z in (("original", original), ("adjusted", adjusted)):
                    pred = pixels(z).unflatten(0, (-1, HORIZON))
                    metrics = {**errors(pred, target), **signed_motion(pred, target, last)}
                    results[label].append(torch.stack(list(metrics.values()), 1).cpu())
        report = {label: dict(zip(metrics, torch.cat(values).double().mean(0).tolist()))
                  for label, values in results.items()}
        print(seed, report, flush=True)
        runs.append(dict(seed=seed, **report))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/f"diagnostic-v15-state-{fraction:g}.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, default=.2)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("Expected fraction in [0,1]")
    audit(args.fraction)
