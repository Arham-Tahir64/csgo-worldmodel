"""Summarize the matched movement screens with round-cluster intervals."""
import argparse
import json

import numpy as np

from cs2_data import CACHE, ROOT

OUT = ROOT/"audit/spatial-dreamer"


def summarize(versions, *, confirmation=False):
    keys = {x["key"]: x["round"] for x in json.loads((CACHE/"index.json").read_text())}
    data = {}
    files = ["motion-confirmation.json"] if confirmation else [f"v{v}-27-5000.json" for v in versions]
    for filename in files:
        result = json.loads((OUT/filename).read_text())
        rows = sorted(result["rows"], key=lambda r: r["index"])
        identity = [(r["index"], r["key"]) for r in rows]
        if data:
            assert identity == panel
        else:
            panel = identity
        for arm in result["report"]:
            records = [r[arm] for r in rows]
            scores = {metric: np.array([r[metric] for r in records])
                      for metric in ("internal", "delayed", "magnitude_error", "change", "static_excess", "lpips")}
            scores["last"] = np.array([r["mae"][-1] for r in records])
            scores["final_pair"] = np.array([r["per_step"][-1] for r in records])
            scores["target_change"] = np.array([np.mean(r["recorded"]) for r in records])
            if arm in data:
                for metric, z in scores.items():
                    np.testing.assert_allclose(z, data[arm][metric], atol=1e-4)
            data[arm] = scores
    rnd = np.array([keys[k] for _, k in panel])
    groups, idx = np.unique(rnd, return_inverse=True)
    size = len(groups)
    weights = np.random.default_rng(2701).multinomial(size, np.full(size, 1/size), 20000)[:, idx]
    weights = weights/weights.sum(1, keepdims=True)
    summary = {}
    for arm, scores in data.items():
        summary[arm] = {}
        for metric, values in scores.items():
            diff = values-data["V25"][metric]
            summary[arm][metric] = dict(mean=float(values.mean()), delta=float(diff.mean()),
                                        interval=np.percentile(weights@diff, [2.5, 97.5]).tolist())
        print(arm, {k: round(v["mean"], 4) for k, v in summary[arm].items()})
        print("vs V25", {k: np.round(summary[arm][k]["interval"], 4).tolist()
                         for k in ("change", "internal", "magnitude_error")})
    tag = "confirmation" if confirmation else "-".join(map(str, versions))
    path = OUT/("movement-stats-"+tag+".json")
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", type=int, nargs="+")
    summarize(parser.parse_args().versions)
