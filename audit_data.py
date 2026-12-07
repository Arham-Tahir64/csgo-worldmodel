"""Audit the prepared release and write a control-overlay replay from training data."""
import argparse
import json

import cv2
import numpy as np

from cs2_data import CACHE, CS2Windows, LATENTS, ROOT


def audit(latent):
    clips = json.loads((CACHE / "index.json").read_text())
    report = {}
    for split in ("train", "val", "test"):
        rows = [r for r in clips if r["split"] == split]
        alignment = np.sum([r["alignment"] for r in rows], axis=0)
        result = dict(matches=len({r["match"] for r in rows}), clips=len(rows),
                      frames=sum(r["frames"] for r in rows), valid_edges=sum(r["valid"] for r in rows),
                      yaw_offset_mae_deg=(alignment[1:] / alignment[0]).tolist(), windows={})
        for horizon in (1, 8, 40, 160):
            ds = CS2Windows(split, horizon=horizon, representation="latent" if latent else "rgb")
            result["windows"][horizon] = len(ds)
            for i in (0, len(ds)//2, len(ds)-1):
                sample = ds[i]
                if not np.all(np.diff(sample["tick"]) == 8):
                    raise ValueError("Window crosses a tick gap")
                if sample["target"].shape[0] != horizon or len(sample["delta"]) != 3 + horizon:
                    raise ValueError("Window/transition length mismatch")
        residuals = []
        delta_sum = np.zeros(2)
        delta_square = np.zeros(2)
        button_count = np.zeros(12, dtype=np.int64)
        latent_sum, latent_square = np.zeros(4), np.zeros(4)
        latent_count = 0
        for r in rows:
            folder = CACHE / split / r["key"]
            with np.load(folder/"labels.npz") as labels:
                diff = np.diff(labels["pose"][:, 3:], axis=0) - labels["delta"]
                residuals.append(np.abs((diff[labels["valid"]] + 180) % 360 - 180))
                if split == "train":
                    actions = labels["delta"][labels["valid"]].astype(np.float64)
                    delta_sum += actions.sum(axis=0)
                    delta_square += np.square(actions).sum(axis=0)
                    button_count += labels["buttons"][labels["valid"]].sum(axis=0, dtype=np.int64)
                    live_frames = np.r_[labels["valid"], False] | np.r_[False, labels["valid"]]
            if latent:
                x = np.load(LATENTS / split / (r["key"] + ".npy"), mmap_mode="r")
                if x.shape != (r["frames"], 4, 16, 28) or x.dtype != np.float16 or not np.isfinite(x).all():
                    raise ValueError(f"Invalid latent array for {r['key']}")
                if split == "train":
                    live = x[live_frames].astype(np.float32)
                    latent_sum += live.sum(axis=(0, 2, 3), dtype=np.float64)
                    latent_square += np.square(live).sum(axis=(0, 2, 3), dtype=np.float64)
                    latent_count += len(live) * 16 * 28
        if split == "train":
            n = result["valid_edges"]
            result["delta_mean"] = (delta_sum / n).tolist()
            result["delta_std"] = np.sqrt(delta_square / n - (delta_sum / n)**2).tolist()
            result["button_frequency"] = (button_count / n).tolist()
            if latent:
                mean = latent_sum / latent_count
                result["latent_channel_mean"] = mean.tolist()
                result["latent_channel_std"] = np.sqrt(latent_square / latent_count - mean**2).tolist()
        residuals = np.concatenate(residuals)
        result["transition_mae_deg_yaw_pitch"] = residuals.mean(axis=0, dtype=np.float64).tolist()
        result["transition_p99_deg_yaw_pitch"] = np.percentile(residuals, 99, axis=0).tolist()
        if np.max(result["transition_p99_deg_yaw_pitch"]) > 0.001:
            raise ValueError(f"Aggregated action deltas disagree with recorded poses in {split}")
        before, aligned, after = result["yaw_offset_mae_deg"]
        if aligned >= min(before, after):
            raise ValueError(f"Ambiguous outgoing action alignment in {split}")
        report[split] = result
    out = ROOT / "audit"
    out.mkdir(exist_ok=True)
    name = "latent" if latent else "rgb"
    (out / f"{name}-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    row = next(r for r in clips if r["split"] == "train" and r["frames"] >= 80)
    folder = CACHE / "train" / row["key"]
    rgb = np.memmap(folder / "rgb.u8", dtype=np.uint8, mode="r", shape=(row["frames"],128,224,3))
    writer = cv2.VideoWriter(str(out / "alignment.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (672, 432))
    if not writer.isOpened():
        raise RuntimeError("Could not open replay writer")
    try:
        with np.load(folder/"labels.npz") as a:
            for i in range(1, min(161, len(rgb))):
                img = cv2.resize(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR), (672,384))
                img = cv2.copyMakeBorder(img, 0, 48, 0, 0, cv2.BORDER_CONSTANT)
                turn = (a["pose"][i,3] - a["pose"][i-1,3] + 180) % 360 - 180
                text = f"tick {a['tick'][i-1]} to {a['tick'][i]} | yaw input {a['delta'][i-1,0]:+.2f} | observed {turn:+.2f}"
                cv2.putText(img, text, (10,415), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                writer.write(img)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent", action="store_true")
    audit(parser.parse_args().latent)
