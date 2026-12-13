"""Read turn direction from generated latent pairs under recorded and reversed controls."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from turn_probe import TurnProbe
from video_model import CONTEXT, HORIZON
from video_v3 import evaluation_window, video_comparison


def scores(yaw, real, recorded, reverse, threshold):
    mask = yaw.abs() >= threshold
    correct = recorded == yaw.sign()
    flipped = reverse == -yaw.sign()
    return dict(count=int(mask.sum()), real=int(((real == yaw.sign()) & mask).sum()),
                recorded=int((correct & mask).sum()), reversed=int((flipped & mask).sum()),
                both=int((correct & flipped & mask).sum()), neutral=int(((recorded == 0) & mask).sum()))


@torch.inference_mode()
def evaluate(path, seed, strength, batch_size=4, split="val"):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model, baseline, parent_label, model_label = video_comparison(saved)
    probe = TurnProbe().cuda().eval()
    probe.load_state_dict(saved["probe"])
    data = CS2Windows(split, context=CONTEXT, horizon=HORIZON)
    indices = torch.linspace(0, len(data) - 1, 256).long().tolist()
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def read(last, frames):
        pairs = torch.cat((last, frames.reshape(-1, HORIZON, *last.shape[2:])), 1)
        return (probe(pairs)[:, :, 0].argmax(-1) - 3).sign()

    def sample(batch, noise, strength):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.sample(batch, noise, strength)

    results = []
    # Generate noise in fixed groups so changing the evaluation batch size
    # leaves each clip's starting noise unchanged.
    noise_blocks = [torch.randn(8, HORIZON, 4, 16, 28, device="cuda", generator=rng)
                    for _ in range(len(indices) // 8)]
    all_noise = torch.cat(noise_blocks)
    windows = [evaluation_window(data, i, saved) for i in indices]
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]["context"]))
    start = 0
    while start < len(order):
        length = len(windows[order[start]]["context"])
        ids = [i for i in order[start:start+batch_size] if len(windows[i]["context"]) == length]
        start += len(ids)
        batch = default_collate([windows[i] for i in ids])
        last = batch["context"][:, -1:].cuda().float()
        target = batch["target"].cuda().float()
        noise = all_noise[ids].flatten(0, 1)
        opposite = dict(batch, delta=batch["delta"].clone())
        opposite["delta"][:, -HORIZON:, 0].neg_()
        signs = [batch["delta"][:, -HORIZON:, 0].cuda(), read(last, target)]
        for generate in (baseline, sample):
            signs.append(read(last, generate(batch, noise, strength)))
            signs.append(read(last, generate(opposite, noise, strength)))
        results.append(torch.stack(signs, -1).flatten(0, 1))
    yaw, real, old, old_flip, new, new_flip = torch.cat(results).T
    report = dict(step=saved["step"], seed=seed, strength=strength, windows=len(indices), split=split,
                  batch_size=batch_size)
    for threshold in (5, 30):
        report[f"yaw_at_least_{threshold}"] = {
            parent_label: scores(yaw, real, old, old_flip, threshold),
            model_label: scores(yaw, real, new, new_flip, threshold),
        }
    out = ROOT / "audit/spatial-dreamer"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{path.stem}-{saved['step']}-seed{seed}-strength{strength:g}-turns.json"
    if split != "val":
        name = f"{split}-{name}"
    (out / name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video-v3.pt")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--strength", type=float, default=.75)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not 0 <= args.strength <= 1:
        parser.error("Strength must be between zero and one")
    evaluate(args.checkpoint, args.seed, args.strength, args.batch_size, args.split)
