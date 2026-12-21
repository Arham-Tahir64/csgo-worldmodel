"""Camera-conditioned attention and paired yaw supervision for the video model."""
import torch
from torch import nn
from torch.nn import functional as F

from video_model import HORIZON, WIDTH, VideoModel


def patch_centers(height, width):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack(((x + .5) / width - .5, (y + .5) / height - .5), -1).flatten(0, 1)


class CameraAttention(nn.Module):
    """Learn query and key features from patch location and orientation relative to the last observation."""

    def __init__(self):
        super().__init__()
        self.register_buffer("observed", patch_centers(4, 7), persistent=False)
        self.register_buffer("future", patch_centers(8, 14), persistent=False)
        self.register_buffer("bands", 2. ** torch.arange(5), persistent=False)
        self.embed = nn.Sequential(nn.Linear(40, 128), nn.SiLU(), nn.Linear(128, WIDTH))
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        # Preserve the parent model at initialization.
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.key.weight)

    def features(self, coords, angles):
        b, steps = angles.shape[:2]
        xy = coords.expand(b, steps, -1, -1) * torch.pi
        orientation = angles.unsqueeze(2).expand(-1, -1, len(coords), -1)
        phase = torch.cat((xy, orientation), -1).unsqueeze(-1) * self.bands
        signals = torch.cat((phase.sin(), phase.cos()), -1).flatten(-2)
        return self.embed(signals.flatten(1, 2))

    def forward(self, delta, length):
        # Sum backwards from the final observation. Only controls up to t enter query t.
        past = -delta[:, :length-1].flip(1).cumsum(1).flip(1)
        past = F.pad(past, (0, 0, 0, 1))
        future = delta[:, length-1:].cumsum(1)
        q = self.query(self.features(self.future, future.deg2rad()))
        k = self.key(self.features(self.observed, past.deg2rad()))
        return q, k


def paired_inputs(batch, count):
    """Duplicate the turn-focused examples. Only reverse yaw on future edges."""
    pair = {k: batch[k][:count].repeat((2,) + (1,) * (batch[k].ndim - 1))
            for k in ("context", "delta", "buttons", "weapon")}
    pair["delta"][count:, -HORIZON:, 0].neg_()
    return pair


def ranking_loss(recorded, reversed_yaw, target, yaw):
    # Compare coarse scene layout so texture alone cannot win the ranking.
    def distance(x):
        coarse = F.avg_pool2d((x - target).flatten(0, 1), 2)
        return coarse.abs().mean((1, 2, 3)).reshape_as(yaw)

    good, bad = distance(recorded), distance(reversed_yaw)
    # Opposite turns can end at the same orientation (0 or 180 degrees).
    weight = yaw.cumsum(1).deg2rad().sin().abs()
    weight = torch.where(weight > .08, weight, 0.)
    penalty = F.relu(.015 + good - bad)
    return ((penalty + .25 * good) * weight).sum() / weight.sum().clamp_min(1.)


class VideoV3(VideoModel):
    def __init__(self, saved):
        trained = saved["model_kind"] == "video_v3"
        parent = saved["parent"] if trained else saved
        if parent["model_kind"] != "video":
            raise ValueError("V3 requires a video checkpoint")
        super().__init__(parent)
        self.adapter.camera = CameraAttention().cuda()
        if trained:
            self.adapter.load_state_dict(saved["ema"])
            self.world.load_state_dict(saved["world"])
        for module in (self.world.control, self.world.gates, self.world.proposal, self.world.prior):
            module.requires_grad_(True)

    def prepare(self, batch):
        condition = super().prepare(batch)
        camera = self.adapter.camera(batch["delta"].cuda().float(), batch["context"].size(1))
        return (*condition, camera)

    def contrast(self, batch):
        # The first half of each batch is sampled from turning sequences. Use the
        # first sampler step for a target-free pair, separate from EDM training.
        count = max(1, len(batch["context"]) // 2)
        pair = paired_inputs(batch, count)
        condition = self.prepare(pair)
        base = condition[0]
        noise = torch.randn_like(base[:count * HORIZON]).repeat(2, 1, 1, 1)
        sigma = base.new_full((len(base), 1, 1, 1), 5.)
        clean = self(noise * sigma, sigma, *condition)
        recorded, reverse = (base + clean).unflatten(0, (2 * count, HORIZON)).chunk(2)
        target = batch["target"][:count].cuda().float()
        yaw = pair["delta"][:count, -HORIZON:, 0].cuda()
        return ranking_loss(recorded, reverse, target, yaw)

    def loss(self, batch, probe):
        return super().loss(batch, probe) + .5 * self.contrast(batch)


MOTION_VIDEO = ("video_v8", "video_v9", "video_v10", "video_v11", "video_v12")
RECURRENT_VIDEO = ("video_v13", "video_v14", "video_v15", "video_v16", "video_v17", "video_v18")
LONG_VIDEO = ("video_v4", "video_v5", "video_v6", "video_v7", *MOTION_VIDEO, *RECURRENT_VIDEO)
VIDEO_KINDS = ("video", "video_v3", *LONG_VIDEO)


def evaluation_window(data, index, saved):
    """Keep target ticks fixed. Only prepend contiguous observations from this round."""
    if saved["model_kind"] in LONG_VIDEO:
        from video_v4 import HISTORY
        long = data.window(index, extra_context=HISTORY-data.context)
        if len(long["context"]) == HISTORY:
            return long
    return data.window(index, extra_context=8-data.context)


def video_comparison(saved):
    """Return the evaluated model and its exact parent sampler at the original precision."""
    if saved["model_kind"] in RECURRENT_VIDEO:
        from video_v13 import RecurrentVideo
        model = RecurrentVideo(saved).eval()
        return model, model.baseline_v10, f"V10 step {saved['v10']['step']}", saved["model_kind"][6:].upper()
    if saved["model_kind"] in MOTION_VIDEO:
        from video_v8 import VideoV8
        from video_v11 import VideoV11
        base = saved.get("v10", saved)
        model = (VideoV11(saved) if "v10" in saved else VideoV8(saved)).eval()
        return model, model.compare_parent, f"V7 step {base['v7']['step']}", saved["model_kind"][6:].upper()
    if saved["model_kind"] in LONG_VIDEO[1:]:
        from video_v5 import VideoV5
        model = VideoV5(saved).eval()
        return model, model.baseline, f"V3 step {saved['v4']['parent']['step']}", saved["model_kind"][-2:].upper()
    if saved["model_kind"] == "video_v4":
        from video_v4 import VideoV4
        model = VideoV4(saved).eval()
        return model, model.baseline, f"V3 step {saved['parent']['step']}", "V4"
    if saved["model_kind"] == "video_v3":
        parent = VideoModel(saved["parent"]).eval()

        def baseline(batch, noise, strength):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return parent.sample(batch, noise, strength)

        return VideoV3(saved).eval(), baseline, f"V2 step {saved['parent']['step']}", "V3"
    if saved["model_kind"] != "video":
        raise ValueError("Expected a video or video_v3 checkpoint")
    model = VideoModel(saved).eval()
    return model, model.baseline, "Frame diffusion", "Video"
