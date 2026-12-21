"""Render V7–V12 on matched validation windows at 125 ms and one second."""
import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from test_dreamer_detail import OUT, draw_grid, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import HISTORY, HORIZON, SCALE, movement_target


@torch.inference_mode()
def preview():
    data = CS2Windows("val", horizon=HORIZON)
    models = []
    for version in (8, 9, 10, 11, 12):
        path = ROOT / f"checkpoints/video-v{version}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] != 25000 or saved["model_kind"] != f"video_v{version}":
            raise ValueError(f"Expected the 25k checkpoint for V{version}")
        models.append(video_comparison(saved)[0])

    # Match evaluate_video's noise draws, including windows skipped below.
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()
    rng = torch.Generator(device="cuda").manual_seed(17)
    seen, rows, labels = set(), [], []
    for start in range(0, len(indices), 4):
        noise = torch.randn(4, HORIZON, 4, 16, 28, device="cuda", generator=rng)
        for k, i in enumerate(indices[start:start+4]):
            window = evaluation_window(data, i, saved)
            if len(window["context"]) != HISTORY:
                continue
            batch = default_collate([window])
            dist = (movement_target(batch["pose"])*SCALE).sum(1).norm().item()
            yaw = batch["delta"][0, -HORIZON:, 0].cumsum(0).abs().max().item()
            group = "Long travel" if dist >= 100 else "Medium travel" if dist >= 15 else "Short travel"
            if yaw >= 30:
                group = "Large turn"
            if group in seen:
                continue
            seen.add(group)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                frames = [models[0].compare_parent(batch, noise[k], .75)]
                frames.extend(m.sample(batch, noise[k], .75) for m in models)
            frames.append(batch["target"][0].cuda())
            for t in (0, HORIZON-1):
                rows.append(torch.stack([f[t] for f in frames]))
                labels.append(f"{group} | {dist:.0f} units at 1 s | peak yaw {yaw:.1f} deg | "
                              f"+{(t+1)*125} ms | window {i}")
        if len(seen) == 4:
            break
    if not rows:
        raise ValueError("No validation windows with full history")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "v7-v12-validation.png"
    draw_grid(load_vae(), rows, ["V7 reference", "V8 joint diffusion", "V9 layout",
                                 "V10 temporal", "V11 reuse", "V12 history", "Decoded target"], name, labels)
    print(OUT / name)


if __name__ == "__main__":
    preview()
