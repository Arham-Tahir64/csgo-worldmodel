"""Fixed one-second V25 comparison on the reserved validation panel. Never select models here."""
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from audit_plateau import gradients
from cache_v4 import digest
from cs2_data import CACHE, ROOT, REVISION, VAE_REVISION, CS2Windows
from experiment_v25 import build
from test_dreamer_detail import OUT, decode, load_vae
from train_v20 import inputs, checkpoint
from video_v3 import video_comparison


def report(rows):
    summary = {}
    keys = ("V10", "V20", "plain", "distribution")
    info = {x["key"]: x["round"] for x in json.loads((CACHE/"index.json").read_text())}
    rounds = np.array([info[r["key"]] for r in rows])
    rng = np.random.default_rng(311)
    for group, name in enumerate(("short", "medium", "long", "turn", "balanced")):
        subset = np.array([group == 4 or r["group"] == group for r in rows])
        scores = {k: np.array([r[k] for r in rows])[subset] for k in keys}
        clusters, idx = np.unique(rounds[subset], return_inverse=True)
        n = len(clusters)
        totals = np.bincount(idx, minlength=n)
        weights = rng.multinomial(n, np.full(n, 1/n), size=20000)
        table = {}
        for k, x in scores.items():
            table[k] = dict(mae=x[:, 0].mean(), lpips=x[:, 1].mean(), align=x[:, 2].mean(),
                            edges=x[:, 3].mean()/x[:, 4].mean())
            if k != "distribution":
                diff = scores["distribution"][:, :2]-x[:, :2]
                by_round = np.stack([np.bincount(idx, weights=col, minlength=n) for col in diff.T], 1)
                sample = (weights @ by_round)/(weights @ totals)[:, None]
                table[k].update(delta=diff.mean(0).tolist(), interval=np.percentile(sample, [2.5, 97.5], axis=0).T.tolist(),
                                wins=(diff < 0).sum(0).tolist())
        summary[name] = table
        print(name, {k: [round(v["mae"], 3), round(v["lpips"], 4)] for k, v in table.items()}, flush=True)
    return summary


@torch.no_grad()
def evaluate():
    import sys
    sys.path.insert(0, str(ROOT/"metrics/site"))
    import lpips
    torch.hub.set_dir(str(ROOT/"metrics/hub"))
    panel = OUT/"reserved-512.json"
    locked = json.loads(panel.read_text())
    assert locked["revision"] == REVISION and locked["vae"] == VAE_REVISION
    windows = locked["windows"]
    assert [sum(w["group"] == g for w in windows) for g in range(4)] == [128]*4
    data = CS2Windows("val", context=16, horizon=8)
    metric = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).cuda().eval()
    vae = load_vae()
    files = {"V10": ROOT/"checkpoints/video-v10.pt", "V20": checkpoint("direct", 20),
             "plain": checkpoint("plain", 25, 25), "distribution": checkpoint("distribution", 25, 25)}
    hashes = {k: digest(p) for k, p in files.items()}
    models = {}
    for k, p in files.items():
        s = torch.load(p, weights_only=True, map_location="cpu")
        assert s["step"] == (25000 if k in ("V10", "V20") else 5000)
        if k in ("plain", "distribution"):
            assert s["parent"] == hashes["V20"] and s["arm"] == k
        models[k] = video_comparison(s)[0] if k == "V10" else build(s).cuda().eval()
    seeds = [17, 42]
    generators = [torch.Generator(device="cuda").manual_seed(seed) for seed in seeds]
    records = []
    occupied = set()
    for i in range(0, len(windows), 8):
        rows = windows[i:i+8]
        samples = [data[r["index"]] for r in rows]
        for r, s in zip(rows, samples):
            assert r["key"] == s["key"] and r["tick"] == int(s["tick"][-8])
            for tick in s["tick"][-8:]:
                pair = s["key"], int(tick)
                assert pair not in occupied
                occupied.add(pair)
        b = default_collate(samples)
        past = {k: b[k] for k in ("context", "delta", "buttons", "weapon")}
        x = {k: v.cuda() for k, v in inputs(past).items()}
        y = decode(vae, b["target"][:, -1].cuda())
        gt = gradients(y[:, None])

        def score(z):
            p = decode(vae, z)
            g = gradients(p[:, None])
            return torch.stack([(p-y).abs().mean((1, 2, 3))*255, metric(2*p-1, 2*y-1).flatten(),
                                F.cosine_similarity(g, gt, dim=2).flatten(),
                                g.abs().mean((1, 2)), gt.abs().mean((1, 2))], 1)

        for name, net in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "V10":
                    outputs = [net.sample(past, torch.randn(64, 4, 16, 28, device="cuda", generator=gen),
                                          .75).reshape_as(b["target"])[:, -1] for gen in generators]
                else:
                    outputs = [net(**x)[:, -1]]
            values = torch.stack([score(z.float()) for z in outputs]).mean(0)
            for r, v in zip(rows, values.tolist()):
                r[name] = v
        records.extend(rows)
        if len(records) % 128 == 0:
            print(len(records), "endpoints", round(torch.cuda.max_memory_reserved()/2**20), "MiB", flush=True)
    summary = report(records)
    result = dict(hash=hashes, panel=digest(panel), seeds=seeds, summary=summary, rows=records)
    (OUT/"v25-confirmation.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    evaluate()
