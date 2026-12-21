"""Compare real versus ablated controls on identical windows, then export motion previews."""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from cache_v4 import digest
from experiment_v25 import build
from experiment_v27 import BASE
from preview_rollout import write_video
from screen import OUT, validation
from test_dreamer_detail import load_vae, decode
from train_v20 import inputs, checkpoint


def checkpoint_set(versions):
    models, hashes = {}, {}
    for version, arm in versions:
        path = BASE if version == 25 else checkpoint(arm, 27, version)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if version in (29, 30, 31):
            assert saved["parent"] == digest(checkpoint("joint", 27, 28))
        elif version != 25:
            assert saved["parent"] == digest(BASE)
        assert saved["arm"] == arm and saved["model_kind"] == f"video_v{version}"
        name = "V29 calibration" if arm == "calibration" else f"V{version}"
        models[name] = build(saved).cuda().eval()
        hashes[name] = digest(path)
    return models, hashes


def controls(x):
    no_keys = dict(x, buttons=x["buttons"].clone())
    no_keys["buttons"][:, :, :7] = 0
    no_view = dict(x, delta=torch.zeros_like(x["delta"]))
    reverse = dict(x, delta=x["delta"].clone())
    reverse["delta"][:, :, 0].neg_()
    return {"real": x, "no_keys": no_keys, "no_view": no_view, "reversed": reverse}


def draw(vae, index, forecasts, target, tag):
    def frames(z):
        raw = (255*decode(vae, z.float())).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(x) for x in raw]
    columns = {name: frames(z) for name, z in forecasts.items()}
    columns["Decoded target"] = frames(target)
    panels = []
    for t in range(8):
        panel = Image.new("RGB", (224*len(columns), 152), "#151820")
        pen = ImageDraw.Draw(panel)
        for i, (label, images) in enumerate(columns.items()):
            pen.text((224*i+6, 5), f"{label}    +{125*(t+1)} ms", fill="white")
            panel.paste(images[t], (224*i, 24))
        panels.append(panel)
    write_video(OUT/f"{tag}-{index}.mp4", panels)
    write_video(OUT/f"{tag}-{index}-slow.mp4", [p for p in panels for _ in range(4)])
    for name, images in columns.items():
        if name != "Decoded target":
            write_video(OUT/f"{name.lower().replace(' ', '-')}-prediction-{index}.mp4", images)


@torch.no_grad()
def review(versions, index):
    models, hashes = checkpoint_set(versions)
    tag = "movement-"+"-".join(k.lower()[1:].replace(" ", "-") for k in models)
    vae = load_vae()
    records = []
    for b in validation():
        x = {k: v.cuda() for k, v in inputs(b).items()}
        truth = b["target"].cuda().float()
        rows = [dict(key=k, index=i) for k, i in zip(b["key"], b["index"].tolist())]
        predictions = {}
        for name, net in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = {k: net(**v) for k, v in controls(x).items()}
            predictions[name] = z["real"]
            # A change to future actions cannot affect time steps already forecast.
            future = dict(x, delta=x["delta"].clone())
            future["delta"][:, 4:, 0] += 45
            with torch.autocast("cuda", dtype=torch.bfloat16):
                altered = net(**future)
            torch.testing.assert_close(altered[:, :4], z["real"][:, :4], atol=0, rtol=0)
            assert not torch.equal(altered[:, 4:], z["real"][:, 4:])
            for r in rows:
                r[name] = {}
            for key, frames in z.items():
                # Temporal prediction error after the first forecast, in latent units.
                mae = (frames-truth).abs().mean((1, 2, 3, 4))
                diff = (frames.diff(dim=1)-truth.diff(dim=1)).abs().mean((1, 2, 3, 4))
                sensitivity = (frames-z["real"]).abs().mean((1, 2, 3, 4))
                for r, vals in zip(rows, torch.stack((mae, diff, sensitivity), 1).tolist()):
                    r[name][key] = vals
        if index in b["index"].tolist():
            j = b["index"].tolist().index(index)
            draw(vae, index, {k: v[j] for k, v in predictions.items()}, truth[j], tag)
        records.extend(rows)
    if index not in [r["index"] for r in records]:
        raise ValueError("Choose one of the 64 historical validation indices")
    summary = {}
    for name in models:
        summary[name] = {key: np.mean([r[name][key] for r in records], axis=0).tolist()
                         for key in records[0][name]}
        print(name, {k: np.round(v, 5).tolist() for k, v in summary[name].items()})
    (OUT/(tag+".json")).write_text(json.dumps(dict(metrics=["latent_mae", "delta_mae", "sensitivity"],
                                                    sha=hashes, summary=summary, rows=records),
                                              indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=5352)
    parser.add_argument("--compact", action="store_true", help="Compare V25 and V31 with the decoded recording")
    parser.add_argument("--v29", choices=("calibration", "relations"))
    parser.add_argument("--v30", action="store_true")
    parser.add_argument("--v31", action="store_true")
    args = parser.parse_args()
    versions = [(25, "distribution"), (27, "motion"), (28, "joint")]
    if args.v29:
        versions.append((29, args.v29))
    if args.v30:
        versions.append((30, "focused"))
    if args.v31:
        versions.append((31, "steady"))
    if args.compact:
        versions = [(25, "distribution"), (31, "steady")]
    review(versions, args.index)
