"""Locked V25, V30 and V31 evaluation on 128 additional validation trajectories."""
import json

import torch
from torch.utils.data import default_collate

from compare_movement import summarize
from cs2_data import CS2Windows
from experiment_v27 import score_motion
from motion_review import checkpoint_set
from screen import OUT, reserve, measure
from test_dreamer_detail import load_vae
from train_v20 import inputs


@torch.no_grad()
def evaluate():
    windows = reserve(motion=True)
    ds = CS2Windows("val", context=16, horizon=8)
    rgb = CS2Windows("val", context=16, horizon=8, representation="rgb")
    models, hashes = checkpoint_set([(25, "distribution"), (30, "focused"), (31, "steady")])

    def batches():
        for offset in range(0, len(windows), 4):
            samples = []
            for row in windows[offset:offset+4]:
                i = row["index"]
                b = ds[i]
                assert row["key"] == b["key"] and int(b["tick"][-8]) == row["tick"]
                samples.append(dict(**b, index=i, raw=rgb[i]["target"]))
            batch = default_collate(samples)
            x = {k: v.cuda() for k, v in inputs(batch).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = {k: net(**x) for k, net in models.items()}
            yield batch, predictions
            if (offset+4) % 32 == 0:
                print(offset+4, "clips evaluated", flush=True)

    tag = "motion-confirmation"
    measure(load_vae(), batches(), tag, extra=score_motion(), show=[w["index"] for w in windows[::20]])
    (OUT/(tag+"-weights.json")).write_text(json.dumps(hashes, indent=2))
    summarize([], confirmation=True)


if __name__ == "__main__":
    evaluate()
