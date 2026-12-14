"""Separate the frozen state readout, one-step inference and open-loop prediction errors."""
import json
from math import log

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT
from test_dreamer_detail import OUT, decode, load_vae
from video_v3 import evaluation_window, video_comparison
from video_v4 import recent


@torch.inference_mode()
def audit():
    saved = torch.load(ROOT/"checkpoints/video-v10.pt", map_location="cpu", weights_only=True)
    assert saved["model_kind"] == "video_v10" and saved["step"] == 25000
    world = video_comparison(saved)[0].parent.world
    vae = load_vae()
    data = CS2Windows("val", horizon=8)
    ids = torch.linspace(0, len(data)-1, 64).long().tolist()
    outputs, probabilities, matches = {}, {}, []

    def pixels(z):
        return torch.cat([decode(vae, part) for part in z.split(8)])*255

    for start in range(0, len(ids), 4):
        samples = [evaluation_window(data, i, saved) for i in ids[start:start+4]]
        for n in {len(w["context"]) for w in samples}:
            b = default_collate([w for w in samples if len(w["context"]) == n])
            inputs = recent(b)
            ctx, truth = inputs["context"].cuda().float(), b["target"].cuda().float()
            actions = world.actions(*(inputs[k].cuda() for k in ("delta", "buttons", "weapon")))
            free = world.imagine_states(ctx, actions)
            # Diagnostic paths. Posterior sees the current observation, prior only its predecessors.
            states, prior, posterior = world.observe(torch.cat((ctx, truth), 1), actions, sample=False)[:3]
            obs = states[:, -8:]
            p = prior[:, -8:].flatten(0, 1)
            q = posterior[:, -8:].flatten(0, 1)
            forecast = world.code(p, sample=False).unflatten(0, truth.shape[:2])
            forced = torch.cat((obs[:, :, :32], forecast), 2)
            torch.testing.assert_close(forced[:, 0], free[:, 0])
            matches.append((p.argmax(2)==q.argmax(2)).float().cpu())
            for name, x in (("prior", p), ("posterior", q)):
                probabilities.setdefault(name, []).append(x.cpu())
            target = pixels(truth.flatten(0, 1))
            for name, state in (("open", free), ("one_step", forced), ("posterior", obs)):
                z = world.decoder(state.flatten(0, 1))
                image = pixels(z)
                def grad(t):
                    return torch.cat([t.diff(dim=d).flatten(1) for d in (-1, -2)], 1)
                a, t = grad(image), grad(target)
                scores = torch.stack([(z-truth.flatten(0, 1)).abs().mean((1, 2, 3)),
                                      (image-target).abs().mean((1, 2, 3)), a.abs().mean(1),
                                      t.abs().mean(1), F.cosine_similarity(a, t)], -1)
                outputs.setdefault(name, []).append(scores.reshape(-1, 8, 5).cpu())

    results = {}
    for name, rows in outputs.items():
        latent, mae, edges, target_edges, alignment = torch.cat(rows).mean(0).T
        results[name] = dict(latent=latent.tolist(), mae=mae.tolist(),
                             relative_edge=(edges/target_edges).tolist(), alignment=alignment.tolist())
    for name, rows in probabilities.items():
        probs = torch.cat(rows)
        freq = F.one_hot(probs.argmax(2), 16).float().mean((0, 2, 3))
        results[name+"_codes"] = dict(effective_categories=(-(freq*freq.clamp_min(1e-9).log()).sum(1)).exp().tolist(),
                                          conditional_bits=float(-(probs*probs.log()).sum(2).mean()/log(2)))
    results["prior_posterior_mode_agreement"] = torch.cat(matches).mean().item()
    print(json.dumps(results))
    (OUT/"plateau-capacity.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    audit()
