"""Compare frozen Dreamer and diffusion strengths on the fixed detail-test windows."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cs2_data import CS2Windows, ROOT
from diffusion_decoder import DiffusionDecoder, condition_batch, frozen_dreamer
from test_dreamer_detail import OUT, decode, draw_grid, load_vae


def metrics(image, reference):
    def gradients(x):
        return torch.cat([x.diff(dim=d).flatten(1) for d in (-2, -1)], 1)

    grad, truth = gradients(image), gradients(reference)
    return torch.stack(((image - reference).abs().flatten(1).mean(1) * 255,
                        grad.abs().mean(1), truth.abs().mean(1),
                        F.cosine_similarity(grad, truth), (grad - truth).abs().mean(1) * 255), 1)


def summarize(rows):
    errors, edges, targets, alignment, gradient_error = torch.cat(rows).mean(0).tolist()
    return dict(pixel_mae=errors, relative_edge=edges/targets, gradient_cosine=alignment,
                gradient_mae=gradient_error)


@torch.inference_mode()
def evaluate(path, steps):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    world = frozen_dreamer(saved["world"])
    decoder = DiffusionDecoder(saved.get("reference", False)).cuda().eval()
    decoder.load_state_dict(saved["ema"])
    vae = load_vae()
    dataset = CS2Windows("val", horizon=8)
    indices = torch.linspace(0, len(dataset)-1, 64).long().tolist()
    strengths = {"dreamer": 0., "half": .5, "three_quarters": .75, "full": 1.}
    times = {"125ms": 0, "1s": 7}
    scores = {name: {t: [] for t in times} for name in strengths}
    generators = [torch.Generator(device="cuda").manual_seed(seed) for seed in (17, 42)]
    panels, labels = [], []
    for j, batch in enumerate(DataLoader(dataset, batch_size=4, sampler=indices)):
        base, state, horizon, reference = condition_batch(world, batch)
        keep = (horizon == 1) | (horizon == 8)
        base, state, horizon = base[keep], state[keep], horizon[keep]
        targets = batch["target"][:, [0, 7]].flatten(0, 1).cuda().float()
        ref = decode(vae, targets)
        for seed_index, rng in enumerate(generators):
            noise = torch.randn(base.shape, device=base.device, generator=rng)
            sampled = decoder.sample(base, state, horizon, reference[keep], noise, steps)
            if not torch.isfinite(sampled).all():
                raise FloatingPointError("Nonfinite sample")
            variants = [targets]
            for name, strength in strengths.items():
                if seed_index and not strength:
                    continue
                prediction = torch.lerp(base, sampled, strength)
                variants.append(prediction)
                values = metrics(decode(vae, prediction), ref)
                for offset, label in enumerate(times):
                    scores[name][label].append(values[offset::2])
            if j in (0, 6, 12) and seed_index == 0:
                for offset, label in enumerate(times):
                    panels.append(torch.stack([v[offset] for v in variants]))
                    labels.append(f"{batch['key'][0]}  |  {label}")
    result = {name: {t: summarize(rows) for t, rows in tasks.items()} for name, tasks in scores.items()}
    result.update(decoder_step=saved["step"], world_step=saved["base_step"], sampler_steps=steps,
                  reference=saved.get("reference", False),
                  seeds=[17, 42], validation_windows=indices)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{path.stem}-{saved['step']}-{steps}eval"
    draw_grid(vae, panels, ["Decoded target", "Dreamer", "50% correction", "75% correction", "Full diffusion"],
              stem + ".png", labels)
    (OUT / (stem + ".json")).write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in strengths}, indent=2))
    print(OUT / (stem + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/diffusion.pt")
    parser.add_argument("--denoise-steps", type=int, default=8)
    args = parser.parse_args()
    if args.denoise_steps < 2:
        parser.error("Choose at least two denoising steps")
    evaluate(args.checkpoint, args.denoise_steps)
