"""Build a resumable 8 fps RGB and transition cache for the pinned Tiny release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import pyarrow.parquet as pq

from cs2_data import CACHE, ROOT
from fetch_data import MANIFEST

POSE = ("pos_x", "pos_y", "pos_z", "yaw", "pitch")


def labels(actions, states, clip):
    frames = len(states)
    if frames != clip["num_frames"] or len(actions) != frames:
        raise ValueError("Label length differs from manifest")
    ticks = states["tick"].astype(np.int64)
    if not np.array_equal(ticks, actions["tick"]) or ticks[0] != clip["frame0_tick"]:
        raise ValueError("Mismatched action/state tick timestamps")
    if clip["fps"] != 32 or clip["frame_tick_stride"] != 2:
        raise ValueError("Unexpected sampling rate")
    frame = np.arange(0, frames, 4)
    # Row i describes the interval from source frame i to i+1.
    intervals = frame[:-1, None] + np.arange(4)
    pose = np.column_stack([states[k] for k in POSE])
    live = (states["player_alive"] == 1) & np.isfinite(pose).all(axis=1)
    valid = (live[:-1] & live[1:] & (np.diff(ticks) == 2)
             & np.isfinite(actions["delta_yaw"][:-1]) & np.isfinite(actions["delta_pitch"][:-1]))
    deltas = np.column_stack([actions[k][intervals].sum(axis=1) for k in ("delta_yaw", "delta_pitch")])
    bits = np.bitwise_or.reduce(actions["buttons"][intervals], axis=1)
    buttons = ((bits[:, None] >> np.arange(12)) & 1).astype(np.uint8)
    selections = actions["weapon_select"][intervals]
    weapon = selections[np.arange(len(intervals)), 3 - (selections[:, ::-1] != 0).argmax(axis=1)]
    # Record absolute error for each candidate offset on exactly the same live intervals.
    idx = np.flatnonzero(valid)
    idx = idx[(idx > 0) & (idx < frames - 2)]
    yaw = np.diff(states["yaw"])[idx]
    errors = [float(np.abs((yaw - actions["delta_yaw"][idx + shift] + 180) % 360 - 180).sum(dtype=np.float64))
              for shift in (-1, 0, 1)]
    return dict(frame=frame, tick=ticks[frame], pose=pose[frame], delta=deltas,
                buttons=buttons, weapon=weapon, valid=valid[intervals].all(axis=1)), [len(idx), *errors]


def prepare_shard(row, clips, splits):
    with tarfile.open(ROOT / row["file"], "r:") as shard:
        keys = [m.name.removesuffix(".rgb.mp4") for m in shard if m.name.endswith(".rgb.mp4")]
        results = []
        for key in keys:
            clip = clips[key]
            dest = CACHE / splits[clip["match_id"]] / key
            if dest.exists():
                results.append(json.loads((dest / "info.json").read_text()))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            def read_member(ext):
                return shard.extractfile(key + ext).read()
            meta = json.loads(read_member(".metadata.json"))
            if meta["sample_key"] != key or meta["map"] != "de_dust2" or meta["frames"] != clip["num_frames"]:
                raise ValueError(f"Clip metadata mismatch: {key}")
            arrays, alignment = labels(*[np.load(io.BytesIO(read_member(ext)), allow_pickle=False)
                                         for ext in (".actions.npy", ".states.npy")], clip)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)
                video = stage / "input.mp4"
                video.write_bytes(read_member(".rgb.mp4"))
                output = stage / "rgb.u8"
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-threads", "2",
                                "-i", str(video), "-an", "-filter_threads", "1", "-vf",
                                r"select=not(mod(n\,4)),scale=224:128:flags=area",
                                "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                                "-f", "rawvideo", "-threads", "1", str(output)], check=True)
                if output.stat().st_size != len(arrays["frame"]) * 128 * 224 * 3:
                    raise ValueError(f"Decoded length mismatch: {key}")
                video.unlink()
                np.savez(stage / "labels.npz", **arrays)
                info = dict(key=key, split=dest.parent.name, match=clip["match_id"],
                            round=clip["round_idx"], pov=clip["pov_idx"], frames=len(arrays["frame"]),
                            valid=int(arrays["valid"].sum()), alignment=alignment)
                (stage / "info.json").write_text(json.dumps(info))
                for attempt in range(8):
                    try:
                        stage.rename(dest)
                        break
                    except PermissionError:
                        if attempt == 7:
                            raise
                        time.sleep(0.1 * (attempt + 1))
            results.append(info)
    print(f"Prepared {len(results)} clips from {row['file']}", flush=True)
    return results


def prepare(workers):
    clips = {r["sample_key"]: r for r in pq.read_table(MANIFEST / "clips.parquet").to_pylist()}
    splits = {}
    for split in ("train", "val", "test"):
        for r in pq.read_table(MANIFEST / f"{split}.parquet").to_pylist():
            if r["match_id"] in splits or r["split"] != split:
                raise ValueError("Invalid official split assignment")
            splits[r["match_id"]] = split
    rows = pq.read_table(MANIFEST / "shards.parquet").to_pylist()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [item for group in pool.map(lambda r: prepare_shard(r, clips, splits), rows) for item in group]
    if len(results) != len(clips) or {r["key"] for r in results} != clips.keys():
        raise ValueError("Prepared inventory differs from the official clip manifest")
    report = CACHE / "index.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(sorted(results, key=lambda r: r["key"])))
    temporary.replace(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args().workers)
