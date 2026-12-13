"""Render held-out frame predictions from a saved training checkpoint."""
import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT, VAE_REVISION
from train import forward_batch
from world_model import LatentPredictor
from motion_model import MotionPredictor
from dreamer import DreamerWorldModel
from spatial_dreamer import SpatialDreamer


@torch.inference_mode()
def dreamer_preview(path, saved, strength, seed):
    dataset = CS2Windows("val", horizon=8)
    video = saved["model_kind"] in ("video", "video_v3", "video_v4", "video_v5", "video_v6")
    from video_v3 import evaluation_window
    index = len(dataset) // 2
    sample = evaluation_window(dataset, index, saved) if video else dataset[index]
    batch = default_collate([sample])
    diffusion = saved["model_kind"] == "diffusion"
    if video:
        from video_v3 import video_comparison
        model, baseline, parent_label, model_label = video_comparison(saved)
        rng = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(batch["target"][0].shape, device="cuda", generator=rng)
        base = baseline(batch, noise, strength)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            imagined = model.sample(batch, noise, strength)
    elif diffusion:
        from diffusion_decoder import DiffusionDecoder, condition_batch, frozen_dreamer
        decoder = DiffusionDecoder(saved.get("reference", False)).cuda().eval()
        decoder.load_state_dict(saved["ema"])
        base, state, horizon, ref = condition_batch(frozen_dreamer(saved["world"]), batch)
        rng = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(base.shape, device=base.device, generator=rng)
        imagined = torch.lerp(base, decoder.sample(base, state, horizon, ref, noise), strength)
    else:
        model = (SpatialDreamer() if saved["model_kind"] == "spatial" else DreamerWorldModel()).cuda().eval()
        model.load_state_dict(saved["model"])
        actions = model.actions(*(batch[k].cuda() for k in ("delta", "buttons", "weapon")))
        imagined = model.imagine(batch["context"].cuda().float(), actions)[0]
    vae = AutoencoderKL.from_pretrained(ROOT / "vae" / VAE_REVISION, use_safetensors=True,
                                        low_cpu_mem_usage=False).cuda().half().eval()
    reference = base if diffusion or video else batch["context"][0, -1:].cuda()
    latents = torch.cat((reference, imagined, batch["target"][0].cuda()))
    decoded = vae.decode(latents.half() / vae.config.scaling_factor).sample
    pixels = ((decoded.float().clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    panels = []
    for i in range(8):
        canvas = Image.new("RGB", (672, 152), "#181818")
        draw = ImageDraw.Draw(canvas)
        left = ("Dreamer", pixels[i]) if diffusion else ("Last observed", pixels[0])
        method = "Diffusion" if diffusion else "Imagined"
        if video:
            left, method = (parent_label, pixels[i]), model_label
        for j, (title, frame) in enumerate([left,
                (f"{method} +{125*(i+1)} ms", pixels[len(reference)+i]), ("Decoded recorded target", pixels[-8+i])]):
            draw.text((224*j+5, 5), title, fill="white")
            canvas.paste(Image.fromarray(frame), (224*j, 24))
        panels.append(canvas)
    suffix = f"-{strength:g}-seed{seed}" if diffusion or video else ""
    output = path.with_name(f"{path.stem}-step-{saved['step']}{suffix}-rollout.gif")
    panels[0].save(output, save_all=True, append_images=panels[1:], duration=125, loop=0)
    print(output.resolve())


@torch.inference_mode()
def preview(path, strength=.75, seed=17):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("model_kind") in ("dreamer", "spatial", "diffusion", "video", "video_v3", "video_v4", "video_v5", "video_v6"):
        return dreamer_preview(path, saved, strength, seed)
    motion = saved.get("model_kind") == "motion"
    model = (MotionPredictor() if motion else LatentPredictor()).cuda().eval()
    model.load_state_dict(saved["model"])
    rgb = CS2Windows("val", representation="rgb")
    dataset = rgb if motion else CS2Windows("val")
    # Select by recorded input alone so checkpoint comparisons use the same scenes.
    rows = []
    for low, high in [(0, 1), (5, 15), (20, 45)]:
        for i in range(0, len(dataset), 37):
            sample = dataset[i]
            if low <= abs(sample["delta"][-1, 0]) < high:
                rows.append((sample, rgb[i]))
                break
    batch = default_collate([sample for sample, _ in rows])
    pred, target, previous = forward_batch(model, batch)
    images = torch.cat([previous, pred, target])
    if not motion:
        vae = AutoencoderKL.from_pretrained(ROOT / "vae" / VAE_REVISION, use_safetensors=True,
                                            low_cpu_mem_usage=False).cuda().half().eval()
        images = (vae.decode(images.half() / vae.config.scaling_factor).sample.float() + 1) / 2
    pixels = (images.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    previous_px, predicted_px, target_px = pixels.reshape(3, len(rows), 128, 224, 3)
    labels = ["Previous frame", "Motion prediction (+125 ms)", "Recorded next frame"] if motion else [
        "Decoded previous frame", "Model prediction (+125 ms)", "Decoded target", "Recorded next frame"]
    canvas = Image.new("RGB", (224 * len(labels), 24 + 150 * len(rows)), "#181818")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((col * 224 + 5, 5), label, fill="white")
    for row, (sample, frames) in enumerate(rows):
        y = 24 + row * 150
        panels = [previous_px[row], predicted_px[row]]
        if not motion:
            panels.append(target_px[row])
        for col, frame in enumerate([*panels, frames["target"][0]]):
            canvas.paste(Image.fromarray(frame), (col * 224, y))
        draw.text((5, y + 130), f"{sample['key']}  |  tick {sample['tick'][-1]}  |  yaw {sample['delta'][-1,0]:+.1f} deg", fill="white")
    output = path.with_name(f"{path.stem}-step-{saved['step']}-comparison.png")
    canvas.save(output)
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("data/checkpoints/baseline.pt"))
    parser.add_argument("--strength", type=float, default=.75, help="Fraction of the diffusion correction")
    parser.add_argument("--seed", type=int, default=17, help="Initial diffusion noise seed")
    args = parser.parse_args()
    if not 0 <= args.strength <= 1:
        parser.error("Choose a strength between zero and one")
    preview(args.checkpoint, args.strength, args.seed)
