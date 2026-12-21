"""Compare geometry and movement on the V31 movement panel, with paired uncertainty."""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import default_collate

from cache_v4 import digest
from cs2_data import CACHE, CS2Windows
from experiment_v25 import build
from experiment_v32 import BASE, geometry_scorer
from experiment_v34 import initialize as controlled
from experiment_v36 import initialize as local
from motion_review import draw
from screen import OUT, measure, reserve
from test_dreamer_detail import load_vae
from train_v20 import checkpoint, inputs
from video_v32 import initialize as scene

TAG = "geometry-check"


def summarize():
    result = json.loads((OUT/f"{TAG}.json").read_text())
    rows = result["rows"]
    keys = {x["key"]: x["round"] for x in json.loads((CACHE/"index.json").read_text())}
    groups, ids = np.unique([keys[r["key"]] for r in rows], return_inverse=True)
    n = len(groups)
    weights = np.random.default_rng(3201).multinomial(n, np.full(n, 1/n), 20000)[:, ids]
    weights = weights/weights.sum(1, keepdims=True)
    long = np.array([r["distance"] >= 100 for r in rows])
    print(len(rows), "windows,", n, "rounds,", long.sum(), "long")
    stats = {}
    for name in ("V31", *(k for k in result["report"] if k != "V31")):
        x = {key: np.array([r[name][key] for r in rows]) for key in rows[0][name]}
        scores = {k: x[k] for k in ("internal", "change", "magnitude_error", "static_excess", "lpips")}
        scores.update(late=x["structure"][:, 4:].mean(1), error=x["layout_error"][:, 4:].mean(1),
                      endpoint=x["mae"][:, -1], recorded=x["recorded"].mean(1), final=x["per_step"][:, -1])
        if name == "V31":
            base = scores
        metrics = {}
        for k, values in scores.items():
            diff = values-base[k]
            metrics[k] = dict(mean=values.mean(), delta=diff.mean(),
                              interval=np.percentile(weights@diff, [2.5, 97.5]).tolist())
        metrics["long"] = dict(mean=scores["late"][long].mean())
        stats[name] = metrics
        print(name, {k: round(v["mean"], 5) for k, v in metrics.items()})
        print("Intervals vs V31", {k: np.round(metrics[k]["interval"], 5).tolist()
                                   for k in ("late", "internal", "endpoint", "change")})
    (OUT/f"{TAG}-stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


@torch.no_grad()
def review(previews_only):
    models = {"V31": build(torch.load(BASE, map_location="cpu", weights_only=True)).cuda().eval()}
    hashes = {"V31": digest(BASE)}
    for version, arm, initialize in [(33, "luminance", scene), (34, "protected", controlled),
                                     (35, "temporal", controlled), (36, "local", local)]:
        path = checkpoint(arm, 32, version)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["parent"] == hashes["V31"] and saved["step"] == 5000
        assert saved["model_kind"] == f"video_v{version}"
        models[f"V{version}"] = initialize(saved, arm).cuda().eval()
        hashes[f"V{version}"] = digest(path)

    def predict(batch):
        x = {k: v.cuda() for k, v in inputs(batch).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return {k: net(**x) for k, net in models.items()}

    vae = load_vae()
    clips = CS2Windows("val", context=4, horizon=8)
    for i in (5352, 0):
        b = default_collate([clips[i]])
        draw(vae, i, {k: z[0] for k, z in predict(b).items() if k != "V33"},
             b["target"][0].cuda().float(), "geometry")
    if previews_only:
        return

    windows = reserve(motion=True)
    ds = CS2Windows("val", context=16, horizon=8)
    rgb = CS2Windows("val", context=16, horizon=8, representation="rgb")

    def batches():
        for offset in range(0, len(windows), 4):
            samples = []
            for row in windows[offset:offset+4]:
                i = row["index"]
                b = ds[i]
                assert row["key"] == b["key"] and int(b["tick"][-8]) == row["tick"]
                samples.append(dict(**b, index=i, raw=rgb[i]["target"]))
            batch = default_collate(samples)
            yield batch, predict(batch)
            if (offset+4) % 32 == 0:
                print(offset+4, "clips evaluated", flush=True)

    measure(vae, batches(), TAG, extra=geometry_scorer(), show=[w["index"] for w in windows[::20]])
    (OUT/f"{TAG}-weights.json").write_text(json.dumps(hashes, indent=2))
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews-only", action="store_true")
    review(parser.parse_args().previews_only)
