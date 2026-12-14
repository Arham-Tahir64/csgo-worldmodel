"""Shared validation-only screens for the post-plateau experiments."""
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from audit_fit import pools
from audit_plateau import gradients
from cs2_data import CACHE, CS2Windows, ROOT, REVISION, VAE_REVISION
from evaluate_video import signed_motion
from test_dreamer_detail import OUT, decode, draw_grid
from video_v3 import evaluation_window
from video_v4 import movement_target, SCALE


def panel(n=64, context=4):
    ds = CS2Windows("val", context=context, horizon=8)
    return ds, torch.linspace(0, len(ds)-1, n).long().tolist()


def reserve(*, motion=False):
    """Exclude old targets plus four frames on either side, per POV."""
    used = {}
    for ds, ids in (panel(), panel(256, 8)):
        for i in ids:
            b = ds[i]
            used.setdefault(b["key"], set()).update(b["frame"][-8:].tolist())
    # Replay the sampling order of audit_fit, including its two training draws.
    train = CS2Windows("train", context=16, horizon=8)
    ds = CS2Windows("val", context=16, horizon=8)
    chosen = torch.load(ROOT/"checkpoints/video-v15.pt", weights_only=True, map_location="cpu")["indices"]
    mask = np.zeros(len(train), dtype=bool)
    mask[chosen.numpy()] = True
    bins, unused = pools(train, mask)
    groups, valid = pools(ds)
    rng = np.random.default_rng(441)
    for labels, eligible in ((bins, mask), (bins, unused), (groups, valid)):
        ids = np.concatenate([rng.choice(np.flatnonzero(eligible & (labels == g)), 256, replace=False)
                              for g in range(4)])
    for i in ids.tolist():
        b = ds[i]
        used.setdefault(b["key"], set()).update(b["frame"][-8:].tolist())
    if motion:
        reserved = json.loads((OUT/"reserved-512.json").read_text())
        for row in reserved["windows"]:
            b = ds[row["index"]]
            assert b["key"] == row["key"] and int(b["tick"][-8]) == row["tick"]
            used.setdefault(b["key"], set()).update(b["frame"][-8:].tolist())

    rng = np.random.default_rng(3127 if motion else 190)
    selected, taken = [], {}
    for key, _, _ in ds.clips:
        with np.load(CACHE/"val"/key/"labels.npz") as data:
            hits = np.flatnonzero(np.isin(data["frame"], list(used.get(key, ()))))
        taken[key] = set((hits[:, None]+np.arange(-4, 5)).ravel().tolist())
    for g in ([None] if motion else range(3, -1, -1)):
        count = 0
        candidates = np.arange(len(ds)) if motion else np.flatnonzero(groups == g)
        for i in rng.permutation(candidates).tolist():
            b = ds[i]
            key = b["key"]
            # Use contiguous cache indices even when source frame numbers skip.
            j = int(np.searchsorted(ds.ends, i, side="right"))
            start = int(ds.clips[j][1][i-(ds.ends[j-1] if j else 0)])+16
            if any(t in taken[key] for t in range(start, start+8)):
                continue
            taken[key].update(range(start, start+8))
            selected.append(dict(index=i, key=key, tick=int(b["tick"][-8]), group=int(groups[i])))
            count += 1
            if count == 128:
                break
        if count < 128:
            raise ValueError((g, count))
    result = json.dumps(dict(revision=REVISION, vae=VAE_REVISION, windows=selected), indent=2)
    path = OUT/("motion-128.json" if motion else "reserved-512.json")
    if path.exists() and path.read_text() != result:
        raise ValueError("The locked sample has changed")
    path.write_text(result)
    print(path, len(selected), flush=True)
    return selected


def validation():
    ds, ids = panel()
    rgb = CS2Windows("val", horizon=8, representation="rgb")
    rows = []
    for i in ids:
        b = evaluation_window(ds, i, {"model_kind": "video_v10"})
        b["index"] = i
        b["raw"] = rgb[i]["target"]
        rows.append(b)
    for n in sorted({len(b["context"]) for b in rows}):
        same = [b for b in rows if len(b["context"]) == n]
        for i in range(0, len(same), 4):
            yield default_collate(same[i:i+4])


@torch.no_grad()
def measure(vae, forecasts, name, extra=None, show=None):
    def pixels(z):
        return torch.cat([decode(vae, x) for x in z.flatten(0, 1).split(8)]).unflatten(0, z.shape[:2])*255

    if show is None:
        show = panel()[1][::10]
    records, grid, labels = [], [], []
    for b, predictions in forecasts:
        truth = b["target"].cuda().float()
        last = b["context"][:, -1:].cuda().float()
        target, anchor = pixels(truth), pixels(last)
        raw = b["raw"].cuda().permute(0, 1, 4, 2, 3).float()
        gt = gradients(target)
        dist = (movement_target(b["pose"]).sum(1)*SCALE).norm(dim=1)
        rows = [dict(index=int(idx), key=k, distance=float(d)) for idx, k, d in zip(b["index"], b["key"], dist)]
        for key, z in predictions.items():
            pred = pixels(z.float())
            g = gradients(pred)
            scores = dict(mae=(pred-target).abs().mean((2, 3, 4)), rgb=(pred-raw).abs().mean((2, 3, 4)),
                          align=F.cosine_similarity(g, gt, dim=2), edge=g.abs().mean(2),
                          target_edge=gt.abs().mean(2), change=pred.diff(dim=1).abs().mean((1, 2, 3, 4)),
                          **signed_motion(pred, target, anchor))
            if extra:
                scores.update(extra(pred/255, target/255))
            for row in rows:
                row[key] = {}
            for metric, values in scores.items():
                for row, value in zip(rows, values.tolist()):
                    row[key][metric] = value
        for j, row in enumerate(rows):
            if row["index"] in show:
                grid.append(torch.stack([last[j, 0], *(z[j, -1].float() for z in predictions.values()), truth[j, -1]]))
                labels.append(f"Validation {row['index']}    +1 s    travel {row['distance']:.0f}")
        records.extend(rows)
    draw_grid(vae, grid, ["Last observed", *predictions, "Decoded target"], name+".png", labels)
    report = {}
    long = np.array([r["distance"] >= 100 for r in records])
    for key in predictions:
        x = {m: np.array([r[key][m] for r in records]) for m in records[0][key]}
        report[key] = dict(mean=x["mae"].mean(), align=x["align"].mean(), last=x["mae"][:, -1].mean(),
                           last_align=x["align"][:, -1].mean(), long=x["mae"][long, -1].mean(),
                           edges=x["edge"].mean()/x["target_edge"].mean(), signed=x["signed"].mean(),
                           shifted=x["shifted"].mean(), change=x["change"].mean(), rgb=x["rgb"][:, -1].mean(),
                           curve=x["mae"].mean(0).tolist())
        if extra:
            report[key].update({k: x[k].mean() for k in ("lpips", "lpips_last", "static_excess")})
        print(key, {k: round(v, 5) for k, v in report[key].items() if k != "curve"}, flush=True)
    (OUT/(name+".json")).write_text(json.dumps(dict(report=report, rows=records), indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reserve()
