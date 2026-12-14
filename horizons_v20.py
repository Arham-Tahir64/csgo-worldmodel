"""Compare forecasts to the same endpoints using strictly earlier starts and a reset diagnostic."""
import json
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from audit_plateau import gradients
from screen import OUT, panel
from test_dreamer_detail import decode, load_vae
from train_v20 import ContinuousWorld, checkpoint


@torch.no_grad()
def audit():
    saved = torch.load(checkpoint("direct", 20), weights_only=True, map_location="cpu")
    model = ContinuousWorld().cuda().eval()
    model.load_state_dict(saved["ema"])
    vae = load_vae()
    ds, ids = panel()
    # Earlier frames may be used as history, but only score the historical endpoints.
    samples = [ds.window(i, extra_context=24) for i in ids]
    samples = [b for b in samples if len(b["context"]) == 28]
    print("Valid endpoints", len(samples), flush=True)
    result = {}
    for offset in range(0, len(samples), 4):
        b = default_collate(samples[offset:offset+4])
        z = torch.cat((b["context"], b["target"]), 1).cuda().float()
        target = decode(vae, z[:, -1])*255
        gt = gradients(target[:, None])
        for n in (1, 8, 16, 32):
            # For n=1 the four frames immediately preceding the target are real.
            ctx = z[:, -n-4:-n]
            controls = {k: b[k][:, -n:].cuda() for k in ("buttons", "delta", "weapon")}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(ctx, **controls)[:, -1]
            p = decode(vae, pred)*255
            g = gradients(p[:, None])
            stats = torch.stack([(p-target).abs().mean((1, 2, 3)), F.cosine_similarity(g, gt, dim=2)[:, 0],
                                 g.abs().mean((1, 2)), gt.abs().mean((1, 2)),
                                 (decode(vae, ctx[:, -1])*255-target).abs().mean((1, 2, 3))], 1)
            result.setdefault(n, []).append(stats)
    report = {}
    for n, rows in result.items():
        mae, align, edge, target_edge, repeat = torch.cat(rows).mean(0).tolist()
        report[n] = dict(mae=mae, alignment=align, edges=edge/target_edge, repeat=repeat)
    print(report)
    (OUT/f"v20-horizon-{saved['step']}.json").write_text(json.dumps(
        dict(windows=len(samples), ticks=[int(b["tick"][-1]) for b in samples], report=report), indent=2))


if __name__ == "__main__":
    audit()
