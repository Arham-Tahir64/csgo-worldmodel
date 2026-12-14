"""Compare cached, uncached and validation coarse errors with identical motion quotas."""
import json
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from cs2_data import CACHE, ROOT, CS2Windows
from video_v3 import video_comparison
from video_v4 import recent


def pools(ds, selected=None):
    bins, mask = [], []
    for end, (key, starts, frames) in zip(ds.ends, ds.clips):
        with np.load(CACHE/ds.split/key/"labels.npz") as labels:
            i = starts+15
            distance = np.linalg.norm(labels["pose"][i+8, :3]-labels["pose"][i, :3], axis=1)
            turns = labels["delta"][i[:, None]+np.arange(8), 0].cumsum(1)
            bins.append(np.where(abs(turns).max(1) >= 30, 3, np.digitize(distance, [15, 100])))
        if selected is not None:
            taken = selected[end-len(starts):end]
            # Target-disjoint from V15 cache within a POV. Context can overlap.
            used = np.zeros(frames, dtype=bool)
            used[starts[taken, None]+15+np.arange(8)] = True
            mask.append(~used[starts[:, None]+15+np.arange(8)].any(1))
    bins = np.concatenate(bins)
    return bins, np.concatenate(mask) if mask else np.ones_like(bins, dtype=bool)


@torch.inference_mode()
def audit():
    saved = torch.load(ROOT/"checkpoints/video-v15.pt", map_location="cpu", weights_only=True)
    model = video_comparison(saved)[0]
    world = model.parent.world
    train = CS2Windows("train", context=16, horizon=8)
    val = CS2Windows("val", context=16, horizon=8)
    selected = np.zeros(len(train), dtype=bool)
    selected[saved["indices"].numpy()] = True
    bins, unused = pools(train, selected)
    vb, all_val = pools(val)
    rng = np.random.default_rng(441)
    results = {}
    for name, ds, groups, mask in (("cached", train, bins, selected), ("uncached", train, bins, unused),
                                   ("validation", val, vb, all_val)):
        ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(mask & (groups==g)), 256, replace=False)
                                      for g in range(4)]))
        records = []
        for i in range(0, len(ids), 32):
            b = default_collate([ds[j] for j in ids[i:i+32].tolist()])
            full = {k: v.cuda() for k, v in b.items() if k in ("context", "delta", "buttons", "weapon")}
            short = recent(full)
            actions = world.actions(*(short[k] for k in ("delta", "buttons", "weapon")))
            states = world.imagine_states(short["context"].float(), actions)
            base = world.decoder(states.flatten(0, 1)).unflatten(0, states.shape[:2])
            ctx, delta, buttons = full["context"].float(), full["delta"].float(), full["buttons"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model.denoiser.memory.observe(ctx, delta, buttons)[-1]
                pred = model.dynamics(states[:, 0], base, velocity, ctx[:, -1], delta[:, -8:], buttons[:, -8:])
            truth = b["target"].cuda().float()
            records.append(torch.stack([(x-truth).abs().mean((1, 2, 3, 4)) for x in (base, pred)], 1))
        errors = torch.cat(records).cpu().numpy()
        results[name] = dict(mae=errors.mean(0).tolist(), strata=[errors[groups[ids]==g].mean(0).tolist()
                                                                  for g in range(4)])
    # Already resident batch, no data loader or VAE time. Warm up before timing.
    b = {k: v[:4] for k, v in full.items()}
    noise = torch.randn(32, 4, 16, 28, device="cuda")
    timings = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name, fn in (("coarse", lambda: model.prepare_sampler(b, model.recurrent_base)),
                         ("through_diffusion", lambda: model.diffuse(b, noise, .75, model.recurrent_base)),
                         ("full", lambda: model.sample(b, noise, .75))):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(24):
                fn()
            torch.cuda.synchronize()
            timings[name] = (perf_counter()-start)*1000/24
    results["batch4_ms"] = timings
    results["parameters"] = {name: sum(p.numel() for p in component.parameters()) for name, component in
                             (("world", world), ("adapter", model.parent.adapter), ("total", model),
                              ("v15", model.dynamics), ("decoder", model.parent.decoder))}
    print(json.dumps(results))
    (ROOT/"audit/spatial-dreamer/plateau-fit.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    audit()
