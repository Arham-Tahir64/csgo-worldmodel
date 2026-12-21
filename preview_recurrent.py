"""Compare recurrent variants with matching noise and the same decoded targets."""
import argparse
import json

import torch
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from test_dreamer_detail import OUT, draw_grid, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import HORIZON


@torch.inference_mode()
def preview(versions, split):
    data = CS2Windows(split, horizon=HORIZON)
    models = []
    for version in versions:
        path = ROOT / f"checkpoints/video-v{version}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] != 25000 or saved["model_kind"] != f"video_v{version}":
            raise ValueError(f"Expected the 25k checkpoint for V{version}")
        models.append(video_comparison(saved)[0])

    # Pick one per category in dataset order, plus the first version's largest
    # one-second gain and regression averaged over both validation noise seeds.
    prefix = "" if split == "val" else "test-"
    source = prefix + f"video-v{versions[0]}-25000"
    reports = [json.loads((OUT/f"{source}-seed{s}-strength0.75.json").read_text())["rows"] for s in (17, 42)]
    changes = {a["index"]: (a["video_last"]+b["video_last"]-a["baseline_last"]-b["baseline_last"])/2
               for a, b in zip(*reports) if a["index"] == b["index"]}
    choices = {}
    for row in reports[0]:
        distance = row["true_distance"]
        label = "Long travel" if distance >= 100 else "Medium travel" if distance >= 15 else "Short travel"
        if row["peak_yaw"] >= 30:
            label = "Large turn"
        choices.setdefault(label, row["index"])
    choices[f"V{versions[0]} largest gain"] = min(changes, key=changes.get)
    choices[f"V{versions[0]} largest regression"] = max(changes, key=changes.get)
    rng = torch.Generator(device="cuda").manual_seed(17)
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()
    rows, labels = [], []
    for start in range(0, len(indices), 4):
        noise = torch.randn(4, HORIZON, 4, 16, 28, device="cuda", generator=rng)
        for k, i in enumerate(indices[start:start+4]):
            if i not in choices.values():
                continue
            label = " / ".join(name for name, j in choices.items() if i == j)
            batch = default_collate([evaluation_window(data, i, saved)])
            images = [models[0].baseline_v10(batch, noise[k], .75)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                images.extend(m.sample(batch, noise[k], .75) for m in models)
            rows.append(torch.stack([batch["context"][0, -1].cuda(), *[x[-1] for x in images],
                                     batch["target"][0, -1].cuda()]))
            labels.append(f"{label} | {split} window {i} | +1000 ms")
    titles = ["Last observed", "V10", *[f"V{v}" for v in versions], "Decoded target"]
    name = f"recurrent-v{versions[0]}-v{versions[-1]}-{split}.png"
    draw_grid(load_vae(), rows, titles, name, labels)
    print(OUT/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="+", type=int)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    preview(args.versions, args.split)
