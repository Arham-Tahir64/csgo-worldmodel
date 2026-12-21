"""Summarize paired video and turn evaluations without running another GPU job."""
import argparse
import json
from statistics import mean, median

from cs2_data import ROOT


def summarize(path, step, seeds, strength, split):
    out = ROOT / "audit/spatial-dreamer"
    rows, turns = [], []
    for seed in seeds:
        prefix = "" if split == "val" else f"{split}-"
        name = f"{prefix}{path}-{step}-seed{seed}-strength{strength:g}"
        rows.append(json.loads((out / f"{name}.json").read_text()))
        turns.append(json.loads((out / f"{name}-turns.json").read_text()))
    indices = [r["index"] for r in rows[0]["rows"]]
    for seed, run, turn in zip(seeds, rows, turns):
        if [r["index"] for r in run["rows"]] != indices or run["video"] != rows[0]["video"]:
            raise ValueError("Mixed evaluation windows or models")
        if any(r["seed"] != seed or r["step"] != step or r.get("split", "val") != split
               or r["strength"] != strength for r in (run, turn)):
            raise ValueError("Mismatched image and direction runs")
    print(f"{path} | {split} | {step} updates | seeds {seeds} | strength {strength:g}")
    print(f"Image windows {len(indices)}, turn windows {turns[0]['windows']}")
    print(f"{'model':<16} {'MAE':>6} {'1 sec':>6} {'delta':>6} {'change':>7} {'edges':>7} "
          f"{'align':>6} {'peak':>6} {'yaw':>7} {'both':>7}")
    for key in ("baseline", "video"):
        label = rows[0][key]
        def metric(k):
            return mean(r["metrics"][f"{key}_{k}"] for r in rows)
        yaw = [t["yaw_at_least_30"][label] for t in turns]
        def rate(k):
            return sum(t[k] for t in yaw) / sum(t["count"] for t in yaw)
        print(f"{label:<16} {metric('mae'):6.2f} {metric('last'):6.2f} {metric('delta_mae'):6.2f} "
              f"{metric('change'):7.2f} {metric('relative_edge'):7.1%} {metric('gradient_cosine'):6.3f} "
              f"{metric('peak_recorded'):6.2f} {rate('recorded'):7.1%} {rate('both'):7.1%}")
        if "video_coarse" in rows[0]["metrics"]:
            print(f"  Latent MAE before diffusion {metric('coarse'):.4f}, "
                  f"at one second {metric('coarse_last'):.4f}")
        overlap = (metric("change")+rows[0]["metrics"]["true_change"]-metric("delta_mae"))/2
        print(f"  Same-sign change overlap {overlap:.3f}, unmatched {metric('change')-overlap:.3f}")
        if all("video_signed" in r["metrics"] for r in rows):
            print(f"  Signed similarity {metric('signed'):.4f}, time-shifted {metric('shifted'):.4f}")
    if all("raw_signed" in r["metrics"] for r in rows):
        def raw(k):
            return mean(r["metrics"]["raw_"+k] for r in rows)
        print(f"Raw diffusion MAE {raw('mae'):.3f}, last {raw('last'):.3f}, change {raw('change'):.3f}, "
              f"signed {raw('signed'):.4f}, time-shifted {raw('shifted'):.4f}")
    print(f"True change {rows[0]['metrics']['true_change']:.2f}, "
          f"peak turns {rows[0]['turns']}, individual large turns {yaw[0]['count']}")
    if "video_position_error" in rows[0]["metrics"]:
        endpoint = mean(r["metrics"]["video_position_error"] for r in rows)
        print(f"Mean endpoint error {endpoint:.2f}, "
              f"stationary baseline {rows[0]['metrics']['true_distance']:.2f}")
    if "video_coarse" in rows[0]["metrics"]:
        for key in ("mae", "last"):
            differences = [mean(w[f"video_{key}"] - w[f"baseline_{key}"] for w in pair)
                           for pair in zip(*(r["rows"] for r in rows))]
            print(f"Paired {key} wins {sum(d < 0 for d in differences)}/{len(indices)}, "
                  f"median error difference {median(differences):+.3f}, "
                  f"range [{min(differences):+.3f}, {max(differences):+.3f}]")
        for low, high in ((0, 15), (15, 100), (100, float("inf"))):
            pairs = [pair for pair in zip(*(r["rows"] for r in rows))
                     if low <= pair[0]["true_distance"] < high]
            if pairs:
                base, full = ([mean(w[k] for w in pair) for pair in pairs]
                              for k in ("baseline_last", "video_last"))
                label = f"{low}+" if low == 100 else f"{low} to <{high}"
                print(f"{label} units at 1 s: {mean(base):.3f} -> {mean(full):.3f}, "
                      f"wins {sum(a < b for a, b in zip(full, base))}/{len(full)}")
    if "zero_xyz_last" in rows[0]["rows"][0]:
        print("One-second pixel MAE by recorded distance (lower is better)")
        print("distance     windows  baseline  zero XYZ  predicted XYZ   wins vs baseline / zero")
        for low, high in ((0, 15), (15, 100), (100, float("inf"))):
            pairs = [pair for pair in zip(*(r["rows"] for r in rows))
                     if low <= pair[0]["true_distance"] < high]
            if not pairs:
                continue
            base, zero, full = ([mean(w[k] for w in pair) for pair in pairs]
                                for k in ("baseline_last", "zero_xyz_last", "video_last"))
            label = f"{low}+" if low == 100 else f"{low} to <{high}"
            wins = [sum(a < b for a, b in zip(full, other)) for other in (base, zero)]
            print(f"{label:<12} {len(pairs):>7} {mean(base):>9.3f} {mean(zero):>9.3f} {mean(full):>14.3f}"
                  f"   {wins[0]} / {wins[1]}")
            if "reverse_xyz_last" in pairs[0][0]:
                reverse = [mean(w["reverse_xyz_last"] for w in pair) for pair in pairs]
                print(f"  reversed XYZ {mean(reverse):.3f}, wins vs reversed "
                      f"{sum(a < b for a, b in zip(full, reverse))}/{len(full)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="Checkpoint stems, e.g. video-v4 video-v5")
    parser.add_argument("--step", type=int, default=25000)
    parser.add_argument("--strength", type=float, default=.75)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    for name in args.names:
        summarize(name, args.step, args.seeds, args.strength, args.split)
