"""Matched validation-only interventions to diagnose the one-second V10 bottleneck."""
import json
from contextlib import ExitStack
from statistics import mean
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from evaluate_video import signed_motion
from test_dreamer_detail import OUT, decode, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import HORIZON, movement_target, recent, SCALE


def gradients(x):
    return torch.cat([x.diff(dim=d).flatten(2) for d in (-2, -1)], 2)


def intervene(model, inputs, initial, mode, velocity):
    # Only the explicit diagnostic below can access future XYZ labels.
    def replace(module):
        observe = module.observe
        def observed(*args):
            mem, h, _ = observe(*args)
            return mem, h, velocity
        return patch.object(module, "observe", observed)

    with ExitStack() as stack, torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "oracle_xyz":
            for m in (model.refiner, model.denoiser.memory):
                stack.enter_context(replace(m))
        elif mode == "eight":
            inputs = recent(inputs)
        elif mode in ("no_movement", "no_camera"):
            k = "buttons" if mode == "no_movement" else "delta"
            inputs = dict(inputs, **{k: inputs[k].clone()})
            inputs[k][:, -HORIZON:, :7] = 0
        elif mode != "v10":
            raise ValueError(mode)
        return model.sample(inputs, initial, .75)


@torch.inference_mode()
def audit():
    saved = torch.load(ROOT/"checkpoints/video-v10.pt", map_location="cpu", weights_only=True)
    assert saved["model_kind"] == "video_v10" and saved["step"] == 25000
    model = video_comparison(saved)[0]
    vae = load_vae()
    data = CS2Windows("val", horizon=HORIZON)
    rgb = CS2Windows("val", horizon=HORIZON, representation="rgb")
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()
    seeds = [17, 42]
    generators = [torch.Generator(device="cuda").manual_seed(s) for s in seeds]

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.split(8)])*255

    def metrics(pred, target, last, raw):
        g, gt = gradients(pred), gradients(target)
        return dict(mae=(pred-target).abs().mean((2, 3, 4)), rgb=(pred-raw).abs().mean((2, 3, 4)),
                    edge=g.abs().mean(2), target_edge=gt.abs().mean(2),
                    align=F.cosine_similarity(g, gt, dim=2),
                    change=pred.diff(dim=1).abs().mean((2, 3, 4)),
                    **signed_motion(pred, target, last))

    rows = []
    for start in range(0, len(indices), 4):
        ids = indices[start:start+4]
        samples = [evaluation_window(data, i, saved) for i in ids]
        blocks = [torch.randn(4, HORIZON, 4, 16, 28, device="cuda", generator=g) for g in generators]
        for n in {len(w["context"]) for w in samples}:
            pos = [j for j, w in enumerate(samples) if len(w["context"]) == n]
            batch = default_collate([samples[j] for j in pos])
            original = default_collate([rgb[ids[j]] for j in pos])
            assert batch["key"] == original["key"] and torch.equal(batch["tick"][:, -8:], original["tick"][:, -8:])
            inputs = {k: batch[k] for k in ("context", "buttons", "delta", "weapon")}
            raw = original["target"].cuda().permute(0, 1, 4, 2, 3).float()
            target = pixels(batch["target"].cuda().float().flatten(0, 1)).unflatten(0, (-1, HORIZON))
            last = pixels(batch["context"][:, -1].cuda().float())[:, None]
            velocity = movement_target(batch["pose"].cuda())
            distance = (velocity.sum(1)*SCALE).norm(dim=1)
            yaw = batch["delta"][:, -8:, 0].cumsum(1).abs().amax(1)
            records = [dict(index=ids[j], key=batch["key"][i], context=n, distance=distance[i].item(),
                            yaw=yaw[i].item(), tick=int(batch["tick"][i, -8])) for i, j in enumerate(pos)]

            def add(label, values):
                for record in records:
                    record[label] = {}
                for k, v in values.items():
                    for record, x in zip(records, v.tolist()):
                        record[label][k] = x

            add("persistence", metrics(last.expand_as(target), target, last, raw))
            add("vae", metrics(target, raw, last, raw))
            preds = []
            for seed, block in zip(seeds, blocks):
                initial = block[pos].flatten(0, 1)
                for mode in ("v10", "no_movement", "no_camera", "eight", "oracle_xyz"):
                    z = intervene(model, inputs, initial, mode, velocity if mode == "oracle_xyz" else None)
                    pred = pixels(z).unflatten(0, (-1, HORIZON))
                    values = metrics(pred, target, last, raw)
                    if mode == "v10":
                        preds.append(pred)
                    else:
                        values["sensitivity"] = (pred-preds[-1]).abs().mean((2, 3, 4))
                    add(f"{mode}_{seed}", values)
            add("noise", dict(sensitivity=(preds[0]-preds[1]).abs().mean((2, 3, 4))))
            rows.extend(records)
        if start % 16 == 0:
            print(f"Validation windows {start+4}/64", flush=True)
    rows.sort(key=lambda r: r["index"])
    for seed in seeds:
        baseline = json.loads((OUT/f"video-v10-25000-seed{seed}-strength0.75.json").read_text())
        assert [r["index"] for r in baseline["rows"]] == indices
        value = mean(mean(r[f"v10_{seed}"]["mae"]) for r in rows)
        print(f"V10 seed {seed} MAE {value:.6f}")
        assert abs(value-baseline["metrics"]["video_mae"]) < .01
    dest = OUT/"plateau-v10.json"
    dest.write_text(json.dumps(dict(seeds=seeds, split="val", oracle="oracle_xyz", rows=rows), allow_nan=False))
    print(dest)


if __name__ == "__main__":
    audit()
