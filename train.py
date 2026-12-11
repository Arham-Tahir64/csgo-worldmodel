"""Train a one-step predictor or recurrent world model on prepared CS2 windows."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate

from cs2_data import CS2Windows, ROOT, VAE_REVISION
from world_model import LatentPredictor
from motion_model import MotionPredictor
from dreamer import DreamerWorldModel
from spatial_dreamer import SpatialDreamer


def forward_batch(model, batch):
    context = batch["context"].cuda()
    if isinstance(model, (DreamerWorldModel, SpatialDreamer)):
        actions = model.actions(*(batch[k].cuda() for k in ("delta", "buttons", "weapon")))
        future = model.imagine(context.float(), actions)
        return future, batch["target"].cuda().float(), context[:, -1:].float().expand_as(future)
    target = batch["target"][:, 0].cuda().float()
    if isinstance(model, MotionPredictor):
        context = context.permute(0, 1, 4, 2, 3).float() / 255
        target = target.permute(0, 3, 1, 2) / 255
    controls = [batch[name][:, 3].cuda() for name in ("delta", "buttons", "weapon")]
    prediction = model(context, *controls)
    return prediction, target, context[:, -1].float()


def image_loss(vae, pred, target):
    def decode(z):
        return vae.decode(z.half() / vae.config.scaling_factor).sample.float()

    actual = decode(target).detach()
    estimate = decode(pred)
    # Compare brightness and the signed edges at their target locations.
    edges = sum(F.l1_loss(estimate.diff(dim=axis), actual.diff(dim=axis)) for axis in (-2, -1))
    return F.l1_loss(estimate, actual) + edges


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    loss_sum = copy_sum = 0.0
    count = 0
    for batch in loader:
        pred, target, previous = forward_batch(model, batch)
        loss_sum += F.smooth_l1_loss(pred, target, reduction="sum").item()
        copy_sum += F.smooth_l1_loss(previous, target, reduction="sum").item()
        count += target.numel()
    model.train()
    return loss_sum / count, copy_sum / count


def train(args):
    filenames = {"motion": "motion.pt", "dreamer": "dreamer.pt", "spatial": "spatial.pt"}
    path = args.checkpoint or Path("data/checkpoints") / filenames.get(args.model, "baseline.pt")
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists. Use --resume or choose another --checkpoint.")
    torch.manual_seed(17)
    sampler = torch.Generator().manual_seed(17)
    saved = torch.load(path, map_location="cpu", weights_only=True) if args.resume else None
    kind = saved.get("model_kind", "latent") if saved else (args.model or "latent")
    if args.model and args.model != kind:
        raise SystemExit("Requested architecture differs from checkpoint")
    rollout_weight = args.rollout_weight
    if rollout_weight is None:
        rollout_weight = saved.get("rollout_weight", 0.0) if saved else 0.0
    if rollout_weight and kind != "spatial":
        raise SystemExit("--rollout-weight requires the spatial Dreamer model")
    detail_weight = args.detail_weight
    if detail_weight is None:
        detail_weight = saved.get("detail_weight", 0.0) if saved else 0.0
    if detail_weight and not rollout_weight:
        raise SystemExit("--detail-weight requires a positive --rollout-weight")
    if args.image_loss and kind != "latent":
        raise SystemExit("--image-loss applies to the one-step latent regressor")
    model = {"motion": MotionPredictor, "dreamer": DreamerWorldModel, "spatial": SpatialDreamer,
             "latent": LatentPredictor}[kind]().cuda()
    recurrent = kind in ("dreamer", "spatial")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    step = 0
    if args.resume:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler"])
        if "cuda_rng" in saved:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        step = saved["step"]
    if step >= args.steps:
        print(f"Checkpoint has reached step {step}. Increase --steps to continue.")
        return
    representation = "rgb" if kind == "motion" else "latent"
    horizon = 8 if recurrent else 1
    training = CS2Windows("train", representation=representation, horizon=horizon)
    vae = None
    if args.image_loss:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(ROOT / "vae" / VAE_REVISION, use_safetensors=True,
                                            low_cpu_mem_usage=False).cuda().half().eval().requires_grad_(False)
    validation = CS2Windows("val", representation=representation, horizon=horizon)
    # Spread a repeatable validation sample across the held-out match.
    indices = torch.linspace(0, len(validation)-1, min(256, len(validation))).long().tolist()
    val_loader = DataLoader(validation, batch_size=args.batch_size, sampler=indices)
    print(f"Training on {torch.cuda.get_device_name()} from step {step} to {args.steps}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for step in range(step + 1, args.steps + 1):
        indices = torch.randint(len(training), (args.batch_size,), generator=sampler).tolist()
        batch = default_collate([training[i] for i in indices])
        if recurrent:
            frames = torch.cat((batch["context"], batch["target"]), dim=1).cuda().float()
            actions = model.actions(*(batch[k].cuda() for k in ("delta", "buttons", "weapon")))
            if kind == "spatial":
                loss = model.training_loss(frames, actions, rollout_weight=rollout_weight, detail_weight=detail_weight,
                                           context_length=batch["context"].size(1))
            else:
                loss = model.training_loss(frames, actions)
        else:
            pred, target, _ = forward_batch(model, batch)
            loss = F.smooth_l1_loss(pred, target)
        if kind == "motion":
            loss = F.l1_loss(pred, target) + .25 * sum(
                F.l1_loss(pred.diff(dim=d), target.diff(dim=d)) for d in (-2, -1))
        if vae is not None:
            loss = loss + image_loss(vae, pred, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if recurrent:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step}  train {loss.item():.5f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            val_loss, copy_loss = validate(model, val_loader)
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(dict(step=step, model_kind=kind, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            sampler=sampler.get_state(), cuda_rng=torch.cuda.get_rng_state(),
                            rollout_weight=rollout_weight, detail_weight=detail_weight), tmp)
            tmp.replace(path)
            print(f"step {step}  val {val_loss:.5f}  copy {copy_loss:.5f}  saved {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000, help="Total optimizer steps, including resumed steps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--model", choices=("dreamer", "spatial", "motion", "latent"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rollout-weight", type=float,
                        help="Spatial Dreamer loss weight for eight imagined steps. Resumes the saved weight by default.")
    parser.add_argument("--detail-weight", type=float, help="Match local latent contrast during imagined steps")
    parser.add_argument("--image-loss", action="store_true", help="Also supervise decoded RGB and spatial gradients")
    args = parser.parse_args()
    if args.detail_weight is not None and not 0 <= args.detail_weight < float("inf"):
        parser.error("Detail weight must be finite and nonnegative")
    if args.rollout_weight is not None and not 0 <= args.rollout_weight < float("inf"):
        parser.error("Rollout weight must be finite and nonnegative")
    if min(args.steps, args.batch_size, args.save_every) < 1:
        parser.error("Steps, batch size, and save interval must be positive")
    train(args)
