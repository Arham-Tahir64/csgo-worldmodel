"""Summarize the paired controls saved by audit_plateau.py and audit_sampling.py."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data/audit/spatial-dreamer"


def summarize():
    report = json.loads((OUT/"plateau-v10.json").read_text())
    sampling = json.loads((OUT/"plateau-sampling.json").read_text())
    rows = report["rows"]
    groups = dict(all=lambda r: True, short=lambda r: r["distance"] < 15,
                  medium=lambda r: 15 <= r["distance"] < 100, long=lambda r: r["distance"] >= 100,
                  turn=lambda r: r["yaw"] >= 30, straight_long=lambda r: r["yaw"] < 30 and r["distance"] >= 100,
                  full_history=lambda r: r["context"] == 16,
                  fixed_zoom=lambda r: r["index"] not in sampling["zoom_windows"])
    result = {}
    for group, select in groups.items():
        subset = [r for r in rows if select(r)]

        def get(name, key):
            return np.array([r[name][key] if name in r else
                             np.mean([r[f"{name}_{s}"][key] for s in report["seeds"]], axis=0) for r in subset])

        baseline = get("v10", "mae")
        values = dict(n=len(subset), seed_difference=get("noise", "sensitivity").mean(0).tolist())
        for method in ("persistence", "v10", "no_movement", "no_camera", "eight", "oracle_xyz", "vae"):
            mae = get(method, "mae")
            entry = dict(mae=mae.mean(), per_frame=mae.mean(0).tolist(),
                         rgb_mae=get(method, "rgb").mean(),
                         change=get(method, "change").mean(),
                         signed=get(method, "signed").mean(), shifted=get(method, "shifted").mean(),
                         align=get(method, "align").mean(0).tolist(),
                         edges=(get(method, "edge").mean(0)/get(method, "target_edge").mean(0)).tolist())
            if method != "vae":
                entry.update(wins=int((mae[:, -1] < baseline[:, -1]).sum()),
                             median_diff=np.median(mae[:, -1]-baseline[:, -1]))
            if method not in ("v10", "persistence", "vae"):
                entry["sensitivity"] = get(method, "sensitivity").mean(0).tolist()
            values[method] = entry
        result[group] = values
    return result


if __name__ == "__main__":
    stats = summarize()
    print("Model            mean    first    last   RGB MAE    change   signed    wins     sensitivity at 1s")
    for group, table in stats.items():
        print(f"{group} (n={table['n']})  seed MAE at 1s {table['seed_difference'][-1]:.2f}")
        for k, v in table.items():
            if isinstance(v, dict):
                print(f"{k:14} {v['mae']:6.3f} {v['per_frame'][0]:7.3f} {v['per_frame'][-1]:7.3f} "
                      f"{v['rgb_mae']:8.3f} {v['change']:8.3f} {v['signed']:8.4f} {v.get('wins', '-'):>6} "
                      f"{v.get('sensitivity', [0])[-1]:10.3f}")
    (OUT/"plateau-summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
