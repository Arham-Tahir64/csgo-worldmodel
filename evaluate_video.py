"""Compare the video adapter and its frozen reference decoder on matched validation clips."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from test_dreamer_detail import OUT, decode, draw_grid, load_vae
from video_model import CONTEXT, HORIZON, VideoModel


def errors(pred, target):
    frame = (pred - target).abs().mean((2, 3, 4))
    change = pred.diff(dim=1)
    return dict(mae=frame.mean(1), first=frame[:, 0], last=frame[:, -1],
                delta_mae=(change - target.diff(dim=1)).abs().mean((1, 2, 3, 4)),
                change=change.abs().mean((1, 2, 3, 4)))


@torch.inference_mode()
def evaluate(path, seed, strength):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["model_kind"] != "video":
        raise ValueError("Expected a trained video checkpoint")
    model = VideoModel(saved).eval()
    vae = load_vae()
    data = CS2Windows("val", horizon=HORIZON)
    indices = torch.linspace(0, len(data) - 1, 64).long().tolist()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{path.stem}-{saved['step']}-seed{seed}-strength{strength:g}"
    rows, panels, labels = [], [], []

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.split(8)]) * 255

    def generate(kind, batch, noise):
        if kind == "baseline":
            return model.baseline(batch, noise, strength)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.sample(batch, noise, strength)

    for start in range(0, len(indices), 4):
        ids = indices[start:start+4]
        windows = [data.window(i, extra_context=CONTEXT-data.context) for i in ids]
        # Assign noise before grouping. At round boundaries the video model may have only four frames.
        noise = torch.randn((len(ids), *windows[0]["target"].shape), generator=rng, device="cuda")
        for length in (data.context, CONTEXT):
            group = [j for j, w in enumerate(windows) if len(w["context"]) == length]
            if not group:
                continue
            batch = default_collate([windows[j] for j in group])
            b = len(group)
            initial = noise[group].flatten(0, 1)
            truth = batch["target"].cuda().float()
            target = pixels(truth.flatten(0, 1)).unflatten(0, (b, HORIZON))
            peak, step = batch["delta"][:, -HORIZON:, 0].cumsum(1).abs().max(1)
            turns = torch.where(peak >= 30)[0]
            records = [dict(index=ids[j], context=length, peak_yaw=peak[i].item(),
                            true_change=target[i].diff(dim=0).abs().mean().item())
                       for i, j in enumerate(group)]
            frames = {}
            for kind in ("baseline", "video"):
                prediction = generate(kind, batch, initial)
                frames[kind] = prediction.unflatten(0, (b, HORIZON))
                pred = pixels(prediction).unflatten(0, (b, HORIZON))
                for metric, values in errors(pred, target).items():
                    for row, value in zip(records, values.tolist()):
                        row[f"{kind}_{metric}"] = value
                if not len(turns):
                    continue
                # Change only future yaw. Compare the same peak frame and reuse the same noise.
                at_peak = target[turns, step[turns]]
                for label, factor in (("recorded", 1), ("zero", 0), ("reversed", -1)):
                    if factor == 1:
                        sample = pred[turns, step[turns]]
                    else:
                        altered = {k: batch[k][turns] for k in ("context", "delta", "buttons", "weapon")}
                        altered["delta"][:, -HORIZON:, 0] *= factor
                        z = generate(kind, altered, noise[[group[i] for i in turns.tolist()]].flatten(0, 1))
                        sample = pixels(z[torch.arange(len(turns)) * HORIZON + step[turns]])
                    for i, value in zip(turns.tolist(), (sample - at_peak).abs().mean((1, 2, 3)).tolist()):
                        records[i][f"{kind}_peak_{label}"] = value
            for i in turns.tolist():
                if len(panels) < 5:
                    t = step[i].item()
                    panels.append(torch.stack((batch["context"][i, -1].cuda(), frames["baseline"][i, t],
                                               frames["video"][i, t], truth[i, t])))
                    labels.append(f"Window {records[i]['index']}  |  +{125*(t+1)} ms  |  {peak[i]:.0f} deg turn")
            rows.extend(records)
    rows.sort(key=lambda r: r["index"])
    metrics = {k: mean(r[k] for r in rows if k in r) for k in sorted(set().union(*rows))
               if k.startswith(("baseline_", "video_", "true_"))}
    result = dict(step=saved["step"], seed=seed, strength=strength, windows=len(rows),
                  short_context=sum(r["context"] < CONTEXT for r in rows),
                  turns=sum(r["peak_yaw"] >= 30 for r in rows), metrics=metrics)
    print(json.dumps(result, indent=2))
    (OUT / f"{name}.json").write_text(json.dumps(dict(**result, rows=rows), indent=2, allow_nan=False))
    if panels:
        draw_grid(vae, panels, ["Last observed", "Frame diffusion", "Video", "Decoded target"],
                  f"{name}.png", labels)
    print(f"Peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video.pt")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--strength", type=float, default=.75)
    args = parser.parse_args()
    if not 0 <= args.strength <= 1:
        parser.error("Strength must be between zero and one")
    evaluate(args.checkpoint, args.seed, args.strength)
