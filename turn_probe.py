"""Learn to read camera turns from real, adjacent latent frames."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from cs2_data import CS2Windows, ROOT


class TurnProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("yaw_bins", torch.tensor([-30., -10., -2., 2., 10., 30.]))
        self.register_buffer("pitch_bins", torch.tensor([-6., -2., -.5, .5, 2., 6.]))
        self.encoder = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 48, 4, stride=2, padding=1), nn.SiLU(),
                                     nn.Conv2d(48, 32, 3, padding=1))
        self.head = nn.Sequential(nn.Linear(14 * 14 + 8 * 8, 128), nn.SiLU(), nn.Linear(128, 14))

    def forward(self, frames):
        x = self.encoder(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
        # Match columns and rows of consecutive frames to estimate horizontal and vertical motion.
        columns = F.normalize(x.flatten(2, 3), dim=2)
        rows = F.normalize(x.transpose(-1, -2).flatten(2, 3), dim=2)
        scores = []
        for features in (columns, rows):
            matches = features[:, :-1].transpose(-1, -2) @ features[:, 1:]
            scores.append(matches.flatten(2))
        return self.head(torch.cat(scores, -1)).unflatten(-1, (2, 7))

    def labels(self, delta):
        return torch.stack((torch.bucketize(delta[..., 0].contiguous(), self.yaw_bins),
                            torch.bucketize(delta[..., 1].contiguous(), self.pitch_bins)), -1)

    def loss(self, frames, delta):
        labels = self.labels(delta)
        logits = self(frames)
        errors = F.cross_entropy(logits.flatten(0, 2), labels.flatten(), reduction="none")
        weight = (1 + (labels - 3).abs()).flatten().float()
        return (errors * weight).sum() / weight.sum()


@torch.inference_mode()
def validate(model):
    data = CS2Windows("val", context=8, horizon=8)
    indices = torch.linspace(0, len(data) - 1, 256).long().tolist()
    predictions, deltas = [], []
    for start in range(0, len(indices), 16):
        batch = default_collate([data[i] for i in indices[start:start+16]])
        frames = torch.cat((batch["context"][:, -1:], batch["target"]), dim=1).cuda().float()
        predictions.append(model(frames).argmax(-1).cpu() - 3)
        deltas.append(batch["delta"][:, -data.horizon:])
    delta = torch.cat(deltas)
    correct = torch.cat(predictions).sign() == delta.sign()
    for axis, threshold in ((0, 5), (0, 30), (1, 2)):
        mask = delta[..., axis].abs() >= threshold
        label = "yaw" if axis == 0 else "pitch"
        print(f"{label} >= {threshold} degrees, correct sign {correct[..., axis][mask].sum()}/{mask.sum()}")


def fit():
    torch.manual_seed(17)
    model = TurnProbe().cuda()
    path = ROOT / "checkpoints/turn-probe.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        print(f"Using existing probe {path}")
        return validate(model.eval())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    data = CS2Windows("train", context=8, horizon=8)
    for step in range(1, 1501):
        b = default_collate([data[i] for i in torch.randint(len(data), (12,)).tolist()])
        frames = torch.cat((b["context"], b["target"]), dim=1).cuda().float()
        loss = model.loss(frames, b["delta"].cuda())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 250 == 0:
            print(f"probe step {step}  loss {loss.item():.3f}", flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    validate(model.eval())


if __name__ == "__main__":
    fit()
