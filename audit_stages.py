"""Where does forecast accuracy change? Validation only, with a separate oracle control."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from evaluate_video import errors
from test_dreamer_detail import OUT, decode, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import HORIZON


@torch.inference_mode()
def audit(checkpoint, seed):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, _, _, name = video_comparison(saved)
    if not hasattr(model, "dynamics") or hasattr(model, "blend") or hasattr(model, "detail"):
        raise ValueError("Expected a V13–V16 recurrent checkpoint")
    vae = load_vae()
    data = CS2Windows("val", horizon=HORIZON)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()
    results = {}

    def pixels(z):
        z = z.reshape(-1, 4, 16, 28)
        return torch.cat([decode(vae, part) for part in z.split(8)]).unflatten(0, (-1, HORIZON))*255

    for start in range(0, len(indices), 4):
        windows = [evaluation_window(data, i, saved) for i in indices[start:start+4]]
        block = torch.randn(4, HORIZON, 4, 16, 28, device="cuda", generator=rng)
        for n in sorted({len(w["context"]) for w in windows}):
            ids = [i for i, w in enumerate(windows) if len(w["context"]) == n]
            batch = default_collate([windows[i] for i in ids])
            inputs = {k: batch[k] for k in ("context", "buttons", "delta", "weapon")}
            noise = block[ids].flatten(0, 1)
            truth = batch["target"].cuda().float().flatten(0, 1)
            target = pixels(truth)

            def score(label, z):
                metrics = errors(pixels(z), target)
                results.setdefault(label, []).extend(zip(*(metrics[k].tolist() for k in ("mae", "last", "change"))))

            for label in ("V10", name, "oracle"):
                def transition(frozen, *args):
                    base = frozen[0]
                    if label == name:
                        base = model.recurrent_base(frozen, *args)
                    elif label == "oracle":
                        # Intentionally noncausal upper-input-quality diagnostic.
                        diff = F.avg_pool2d(truth-base, 2)
                        base = base + diff.repeat_interleave(2, -2).repeat_interleave(2, -1)
                    coarse.append(base)
                    return base

                coarse = []
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    final, args, _ = model.forecast(inputs, noise, .75, transition=transition)
                    spatial = model.mixer.spatial(*args)
                for stage, z in zip(("coarse", "diffusion", "spatial", "final"), (coarse[0], args[0], spatial, final)):
                    score(f"{label}_{stage}", z)
    summary = {}
    for label, rows in results.items():
        assert len(rows) == len(indices)
        summary[label] = dict(zip(("mae", "last", "change"), map(mean, zip(*rows))))
        print(label, *(round(x, 3) for x in summary[label].values()))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f"diagnostic-{checkpoint.stem}-{saved['step']}-seed{seed}.json"
    path.write_text(json.dumps(dict(split="val", seed=seed, windows=len(indices), strength=.75,
                                    oracle_uses_future_targets=True, stages=summary), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/video-v15.pt")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    audit(args.checkpoint, args.seed)
