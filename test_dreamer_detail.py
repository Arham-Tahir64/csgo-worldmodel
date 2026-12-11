"""Run the single-clip capacity test and the held-out detail comparison on the local GPU."""
import argparse
import json

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate
from PIL import Image, ImageDraw
from diffusers import AutoencoderKL

from cs2_data import CS2Windows, ROOT, VAE_REVISION
from dreamer import DreamerWorldModel
from spatial_dreamer import SpatialDreamer

OUT = ROOT / "audit" / "spatial-dreamer"


def inputs(model, batch):
    frames = torch.cat((batch["context"], batch["target"]), 1).cuda().float()
    actions = model.actions(*(batch[k].cuda() for k in ("delta", "buttons", "weapon")))
    return frames, actions


def overfit(steps):
    torch.manual_seed(17)
    data = CS2Windows("train", horizon=8)
    pool = [data[i] for i in range(32)]
    assert len({s["key"] for s in pool}) == 1
    model = SpatialDreamer().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    @torch.no_grad()
    def measure():
        model.eval()
        f, a = inputs(model, default_collate(pool))
        states = model.observe(f, a)[0]
        recon = model.decoder(states.flatten(0, 1)).reshape_as(f)
        model.train()
        return F.mse_loss(recon, f).item()
    before = measure()
    for step in range(steps):
        b = default_collate([pool[i] for i in torch.randint(32, (8,)).tolist()])
        loss = model.training_loss(*inputs(model, b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        opt.step()
    after = measure()
    f, a = inputs(model.eval(), default_collate([pool[16]]))
    with torch.no_grad():
        recon = model.decoder(model.observe(f, a)[0][:, 4])
        vae = load_vae()
        panel = torch.cat((f[:, 4], recon))
        draw_grid(vae, [panel], ["VAE target", "Spatial reconstruction"], "single-clip.png")
    record = dict(clip=pool[0]["key"], steps=steps, windows=32, initial_mse=before, final_mse=after)
    print(record, flush=True)
    (OUT / "single-clip.json").write_text(json.dumps(record, indent=2))


def load_vae():
    return AutoencoderKL.from_pretrained(ROOT / "vae" / VAE_REVISION, use_safetensors=True,
                                         low_cpu_mem_usage=False).cuda().half().eval()


def decode(vae, z):
    return (vae.decode(z.half() / vae.config.scaling_factor).sample.float() * .5 + .5).clamp(0, 1)


def draw_grid(vae, rows, titles, name, row_labels=None):
    height = 150 if row_labels else 128
    image = Image.new("RGB", (224 * len(titles), 24 + height * len(rows)))
    pen = ImageDraw.Draw(image)
    for col, title in enumerate(titles):
        pen.text((224 * col + 4, 5), title)
    for row, latents in enumerate(rows):
        top = 24 + height * row
        if row_labels:
            pen.text((4, top + 3), row_labels[row])
            top += 22
        pixels = (decode(vae, latents) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for col, frame in enumerate(pixels):
            image.paste(Image.fromarray(frame), (224 * col, top))
    image.save(OUT / name)


@torch.inference_mode()
def compare(rollout=False):
    data = CS2Windows("val", horizon=8)
    indices = torch.linspace(0, len(data)-1, 64).long().tolist()
    vae = load_vae()
    scores, panels = {}, {}
    if rollout:
        names = ["spatial", "spatial-control", "spatial-rollout", "spatial-detail"]
        titles = ["VAE target", "Original 10k", "Extra 1k", "Rollout loss", "Rollout + contrast"]
        prefix = "rollout-"
    else:
        names = ["dreamer", "spatial"]
        titles = ["VAE target", "Vector Dreamer", "Spatial Dreamer"]
        prefix = ""
    for name in names:
        ck = torch.load(ROOT / "checkpoints" / (name + ".pt"), weights_only=True, map_location="cpu")
        cls = SpatialDreamer if ck["model_kind"] == "spatial" else DreamerWorldModel
        model = cls().cuda().eval()
        model.load_state_dict(ck["model"])
        tasks = {"reconstruction": [], "125ms": [], "1s": []}
        for j, b in enumerate(DataLoader(data, batch_size=4, sampler=indices)):
            f, a = inputs(model, b)
            observed = model.decoder(model.observe(f[:, :5], a[:, :4])[0][:, 4])
            future = model.imagine(f[:, :4], a)
            for label, pred, target in [("reconstruction", observed, f[:, 4]),
                                        ("125ms", future[:, 0], f[:, 4]), ("1s", future[:, -1], f[:, -1])]:
                rgb, ref = decode(vae, pred), decode(vae, target)
                grad = [rgb.diff(dim=d) for d in (-1, -2)]
                truth = [ref.diff(dim=d) for d in (-1, -2)]
                # Signed gradient alignment measures whether edges agree in position and direction.
                alignment = F.cosine_similarity(torch.cat([g.flatten(1) for g in grad], 1),
                                                torch.cat([g.flatten(1) for g in truth], 1))
                tasks[label].append([float((rgb-ref).abs().mean()),
                                     sum(float(g.abs().mean()) for g in grad)/2,
                                     sum(float(g.abs().mean()) for g in truth)/2,
                                     sum(float((g-t).abs().mean()) for g,t in zip(grad,truth))/2,
                                     float(alignment.mean())])
                if j == 6:
                    panels.setdefault(label, [target[0]]).append(pred[0])
        scores[name] = {"steps": ck["step"], "rollout_weight": ck.get("rollout_weight", 0.0),
                        "detail_weight": ck.get("detail_weight", 0.0)}
        for label, batches in tasks.items():
            mae, edge, refedge, err, alignment = torch.tensor(batches).mean(0).tolist()
            scores[name][label] = dict(pixel_mae=255*mae, relative_edge=edge/refedge,
                                       gradient_mae=255*err, gradient_cosine=alignment)
    draw_grid(vae, [torch.stack(panels[k]) for k in ("reconstruction","125ms","1s")],
              titles, prefix + "comparison.png",
              ["Reconstruction after seeing frame", "Imagined +125 ms", "Imagined +1 second"])
    (OUT / (prefix + "validation.json")).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=("overfit", "compare", "rollout"))
    parser.add_argument("--steps", type=int, default=3000, help="Optimizer updates in the single-clip test")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.test == "overfit":
        overfit(args.steps)
    else:
        compare(rollout=args.test == "rollout")
