"""Compare the video adapter and its parent model on matched validation clips."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from evaluate_diffusion import metrics as frame_metrics, summarize
from test_dreamer_detail import OUT, decode, draw_grid, load_vae
from video_model import CONTEXT, HORIZON
from video_v3 import evaluation_window, video_comparison
from video_v4 import HISTORY, SCALE, movement_target


def errors(pred, target):
    frame = (pred - target).abs().mean((2, 3, 4))
    change = pred.diff(dim=1)
    return dict(mae=frame.mean(1), first=frame[:, 0], last=frame[:, -1],
                delta_mae=(change - target.diff(dim=1)).abs().mean((1, 2, 3, 4)),
                change=change.abs().mean((1, 2, 3, 4)))


def signed_motion(pred, target, last):
    """Compare pooled changes, including the first transition, with a time-shifted control."""
    def changes(x):
        sequence = torch.cat((last, x), 1)
        pooled = F.avg_pool2d(sequence.flatten(0, 1), 8)
        return pooled.reshape(len(x), sequence.size(1), -1).diff(dim=1)
    p, t = changes(pred), changes(target)
    def similarity(a):
        return (2*(a*t).sum((1, 2))) / ((a.square()+t.square()).sum((1, 2))+1e-6)
    return dict(signed=similarity(p), shifted=similarity(p.roll(1, 1)))


@torch.inference_mode()
def evaluate(path, seed, strength, split="val", zero_motion=False):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model, baseline, parent_label, model_label = video_comparison(saved)
    vae = load_vae()
    data = CS2Windows(split, horizon=HORIZON)
    indices = torch.linspace(0, len(data) - 1, 64).long().tolist()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{path.stem}-{saved['step']}-seed{seed}-strength{strength:g}"
    if zero_motion:
        if not hasattr(model, "zero_motion") or hasattr(model, "dynamics"):
            raise ValueError("This checkpoint has no translation-conditioned denoiser")
        model.zero_motion = True
        name += "-zero-motion"
    if split != "val":
        name = f"{split}-{name}"
    rows, panels, labels = [], [], []
    paired_panels = []
    detail = {"baseline": [], "video": []}

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.split(8)]) * 255

    def generate(kind, batch, noise):
        if kind == "baseline":
            return baseline(batch, noise, strength)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.sample(batch, noise, strength)

    for start in range(0, len(indices), 4):
        ids = indices[start:start+4]
        windows = [evaluation_window(data, i, saved) for i in ids]
        # Assign noise before grouping. At round boundaries the video model may have only four frames.
        noise = torch.randn((len(ids), *windows[0]["target"].shape), generator=rng, device="cuda")
        for length in sorted({len(w["context"]) for w in windows}):
            group = [j for j, w in enumerate(windows) if len(w["context"]) == length]
            if not group:
                continue
            batch = default_collate([windows[j] for j in group])
            b = len(group)
            initial = noise[group].flatten(0, 1)
            truth = batch["target"].cuda().float()
            target = pixels(truth.flatten(0, 1)).unflatten(0, (b, HORIZON))
            last = pixels(batch["context"][:, -1].float().cuda())[:, None]
            peak, step = batch["delta"][:, -HORIZON:, 0].cumsum(1).abs().max(1)
            turns = torch.where(peak >= 30)[0]
            records = [dict(index=ids[j], context=length, peak_yaw=peak[i].item(),
                            true_change=target[i].diff(dim=0).abs().mean().item())
                       for i, j in enumerate(group)]
            if hasattr(model, "refiner"):
                memory = model.denoiser.memory if hasattr(model, "denoiser") else model.refiner
                vel = memory.observe(batch["context"].cuda().float(), batch["delta"].cuda().float(),
                                     batch["buttons"].cuda())[-1]
                displacement = movement_target(batch["pose"].cuda()).sum(1) * SCALE
                error = (vel.sum(1)*SCALE - displacement).norm(dim=1)
                for row, e, d in zip(records, error.tolist(), displacement.norm(dim=1).tolist()):
                    row.update(video_position_error=e, true_distance=d)
            if hasattr(model, "dynamics"):
                def coarse_errors(_, args, output):
                    for key, pred in (("baseline", args[1]), ("video", output)):
                        err = (pred - truth).abs().mean((2, 3, 4))
                        for row, values in zip(records, err.tolist()):
                            row[f"{key}_coarse"] = mean(values)
                            row[f"{key}_coarse_last"] = values[-1]
                with model.dynamics.register_forward_hook(coarse_errors):
                    if hasattr(model, "detail"):
                        sources = []
                        with model.detail.register_forward_pre_hook(lambda _, args: sources.append(args[0])):
                            recurrent_prediction = generate("video", batch, initial)
                        source = pixels(sources[0].flatten(0, 1)).unflatten(0, (b, HORIZON))
                        raw_metrics = {**errors(source, target), **signed_motion(source, target, last)}
                        for key, values in raw_metrics.items():
                            for row, value in zip(records, values.tolist()):
                                row[f"raw_{key}"] = value
                    else:
                        recurrent_prediction = generate("video", batch, initial)
            elif hasattr(model, "zero_motion") and not zero_motion:
                # Use the very same ticks and noise. Decode only the endpoint for this control.
                model.zero_motion = True
                try:
                    neutral = generate("video", batch, initial)[HORIZON-1::HORIZON]
                finally:
                    model.zero_motion = False
                neutral_error = (pixels(neutral) - target[:, -1]).abs().mean((1, 2, 3))
                for row, value in zip(records, neutral_error.tolist()):
                    row["zero_xyz_last"] = value
                if saved["model_kind"] != "video_v8":
                    model.reverse_motion = True
                    try:
                        reverse = generate("video", batch, initial)[HORIZON-1::HORIZON]
                    finally:
                        model.reverse_motion = False
                    reverse_error = (pixels(reverse) - target[:, -1]).abs().mean((1, 2, 3))
                    for row, value in zip(records, reverse_error.tolist()):
                        row["reverse_xyz_last"] = value
            frames = {}
            reversed_frames = {}
            for kind in ("baseline", "video"):
                prediction = (recurrent_prediction if kind == "video" and hasattr(model, "dynamics")
                              else generate(kind, batch, initial))
                frames[kind] = prediction.unflatten(0, (b, HORIZON))
                pred = pixels(prediction).unflatten(0, (b, HORIZON))
                detail[kind].append(frame_metrics(pred.flatten(0, 1) / 255, target.flatten(0, 1) / 255))
                for metric, values in {**errors(pred, target), **signed_motion(pred, target, last)}.items():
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
                        same_noise = initial.unflatten(0, (b, HORIZON))[turns].flatten(0, 1)
                        z = generate(kind, altered, same_noise)
                        selected = z[torch.arange(len(turns)) * HORIZON + step[turns]]
                        if label == "reversed":
                            reversed_frames[kind] = selected
                        sample = pixels(selected)
                    for i, value in zip(turns.tolist(), (sample - at_peak).abs().mean((1, 2, 3)).tolist()):
                        records[i][f"{kind}_peak_{label}"] = value
            for j, i in enumerate(turns.tolist()):
                if len(panels) < 5:
                    t = step[i].item()
                    panels.append(torch.stack((batch["context"][i, -1].cuda(), frames["baseline"][i, t],
                                               frames["video"][i, t], truth[i, t])))
                    paired_panels.append(torch.stack((frames["baseline"][i, t], reversed_frames["baseline"][j],
                                                      frames["video"][i, t], reversed_frames["video"][j],
                                                      truth[i, t])))
                    labels.append(f"Window {records[i]['index']}  |  +{125*(t+1)} ms  |  {peak[i]:.0f} deg turn")
            rows.extend(records)
    rows.sort(key=lambda r: r["index"])
    metrics = {k: mean(r[k] for r in rows if k in r) for k in sorted(set().union(*rows))
               if k.startswith(("baseline_", "video_", "true_", "raw_"))}
    for kind, values in detail.items():
        summary = summarize(values)
        for key in ("relative_edge", "gradient_cosine", "gradient_mae"):
            metrics[f"{kind}_{key}"] = summary[key]
    result = dict(step=saved["step"], seed=seed, strength=strength, windows=len(rows), split=split,
                  baseline=parent_label, video=model_label, zero_motion=zero_motion,
                  short_context=sum(r["context"] < (HISTORY if hasattr(model, "refiner") else CONTEXT)
                                    for r in rows),
                  turns=sum(r["peak_yaw"] >= 30 for r in rows), metrics=metrics)
    print(json.dumps(result, indent=2))
    (OUT / f"{name}.json").write_text(json.dumps(dict(**result, rows=rows), indent=2, allow_nan=False))
    if panels:
        draw_grid(vae, panels, ["Last observed", parent_label, model_label, "Decoded target"],
                  f"{name}.png", labels)
        draw_grid(vae, paired_panels, [parent_label, parent_label + " reversed", model_label,
                                      model_label + " reversed", "Decoded target"], f"{name}-yaw.png", labels)
    print(f"Peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video.pt")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--zero-motion", action="store_true", help="Zero only the new XYZ input to diffusion")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--strength", type=float, default=.75)
    args = parser.parse_args()
    if not 0 <= args.strength <= 1:
        parser.error("Strength must be between zero and one")
    evaluate(args.checkpoint, args.seed, args.strength, args.split, args.zero_motion)
