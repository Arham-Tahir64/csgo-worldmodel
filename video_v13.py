"""Action-conditioned recurrent dynamics before the frozen V10 diffusion sampler."""
import torch
from torch import nn
from torch.nn import functional as F

from video_v4 import HORIZON
from video_v5 import smooth
from video_v8 import VideoV8
from video_v18 import DetailEDM, detail_noise


class Dynamics(nn.Module):
    """An additional recurrent state, initialized from Dreamer's first imagined state."""
    def __init__(self):
        super().__init__()
        self.init = nn.Conv2d(96+16, 48, 3, padding=1)
        self.controls = nn.Sequential(nn.Linear(26, 64), nn.SiLU(), nn.Linear(64, 32))
        self.inputs = nn.Conv2d(48, 48, 3, padding=1)
        self.transition = nn.Conv2d(96, 96, 3, padding=1)
        self.read = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(64, 16, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.read[-2].weight)
        nn.init.zeros_(self.read[-2].bias)

    def forward(self, first, coarse, velocity, last, delta, buttons):
        angles = torch.cat((delta, delta.cumsum(1)), -1).deg2rad()
        actions = torch.cat((angles.sin(), angles.cos(), velocity,
                             velocity.cumsum(1)/HORIZON, buttons.float()), -1)
        fields = self.controls(actions).flatten(0, 1)[:, :, None, None].expand(-1, -1, 8, 14)
        tiles = F.pixel_unshuffle(coarse.flatten(0, 1), 2)
        encoded = self.inputs(torch.cat((tiles, fields), 1)).unflatten(0, coarse.shape[:2])
        h = self.init(torch.cat((first, F.pixel_unshuffle(last, 2)), 1)).tanh()
        hidden = []
        for x in encoded.unbind(1):
            update, proposal = self.transition(torch.cat((h, x), 1)).chunk(2, 1)
            h = torch.lerp(h, proposal.tanh(), update.sigmoid())
            hidden.append(h)
        features = torch.cat((torch.stack(hidden, 1).flatten(0, 1), tiles), 1)
        return coarse + self.read(features).float().tanh().reshape_as(coarse)

    def objective(self, pred, b):
        truth, last = b["target"], b["last"][:, None]
        def change(x):
            return torch.cat((last, x), 1).diff(dim=1)
        error = pred-truth
        return (error.abs().mean() + .6*F.avg_pool2d(error.flatten(0, 1), 2).abs().mean()
                + .3*F.l1_loss(change(pred), change(truth)))


class TravelDynamics(Dynamics):
    """Phase out large recurrent changes as translation moves beyond the observed scene."""
    def forward(self, first, coarse, velocity, last, delta, buttons):
        proposed = super().forward(first, coarse, velocity, last, delta, buttons)
        distance = velocity.cumsum(1).norm(dim=-1)
        trust = 1 / (1 + (distance/1.75).square())
        return torch.lerp(coarse, proposed, trust[..., None, None, None])

    def objective(self, pred, b):
        # Reward correctly placed edges instead of increasing contrast everywhere.
        err = pred - b["target"]
        edges = err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean()
        return super().objective(pred, b) + .12*edges


class BandDynamics(TravelDynamics):
    """Separate local detail from large-scale appearance over the predicted path."""
    def forward(self, first, coarse, velocity, last, delta, buttons):
        proposed = Dynamics.forward(self, first, coarse, velocity, last, delta, buttons)
        change = proposed - coarse
        layout = F.avg_pool2d(change.flatten(0, 1), 5, 1, 2, count_include_pad=False).reshape_as(change)
        speed = velocity.norm(dim=-1)
        path = speed.cumsum(1)
        # Total path length includes backtracking. The speed term also protects early frames.
        risk = (path/1.5).square() + (speed/.55).square()
        trust = (1 / (1 + risk))[..., None, None, None]
        return coarse + trust * (change - layout) + trust.square() * layout

    def objective(self, pred, b):
        err = pred - b["target"]
        return super().objective(pred, b) + .4*err.mean((-2, -1)).abs().mean()


DYNAMICS = {"video_v13": Dynamics, "video_v14": TravelDynamics, "video_v15": BandDynamics,
            "video_v16": TravelDynamics}


class FilterBlend(nn.Module):
    """Combine V15's diffusion and filtered forecast at their original locations."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(24, 48, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(48, 2, 1))

    def forward(self, source, filtered, last, velocity, delta):
        previous = torch.cat((last[:, None], filtered[:, :-1]), 1)
        controls = torch.cat((velocity, velocity.cumsum(1)/HORIZON, delta/30), -1)
        fields = controls[..., None, None].expand(-1, -1, -1, *source.shape[-2:])
        x = torch.cat((source, filtered, previous, last[:, None].expand_as(source), fields), 2)
        weights = self.net(x.flatten(0, 1)).float().sigmoid().unflatten(0, source.shape[:2])
        layout, detail = weights.chunk(2, 2)
        diff = source-filtered
        low = smooth(diff)
        return filtered + layout*low + detail*(diff-low)

    def objective(self, pred, b):
        truth = b["target"]
        err = pred-truth
        change = F.pad(err, (0, 0, 0, 0, 0, 0, 1, 0)).diff(dim=1)
        def energy(x):
            return (F.avg_pool2d(x.flatten(0, 1).square(), 4)+1e-6).sqrt()
        return (err.abs().mean() + .45*change.abs().mean()
                + .6*F.l1_loss(energy(pred-smooth(pred)), energy(truth-smooth(truth)))
                + .4*F.avg_pool2d(err.flatten(0, 1), 3, 1).abs().mean())


class RecurrentVideo(VideoV8):
    def __init__(self, saved):
        super().__init__(saved["v10"])
        self.requires_grad_(False)
        if saved["model_kind"] in ("video_v17", "video_v18"):
            self.dynamics = BandDynamics().cuda().requires_grad_(False)
            self.dynamics.load_state_dict(saved["v15_ema"])
            if saved["model_kind"] == "video_v18":
                self.detail = DetailEDM().cuda()
                self.detail.load_state_dict(saved["ema"])
            else:
                self.blend = FilterBlend().cuda()
                self.blend.load_state_dict(saved["ema"])
        else:
            self.dynamics = DYNAMICS[saved["model_kind"]]().cuda()
            self.dynamics.load_state_dict(saved["ema"])

    @torch.no_grad()
    def baseline_v10(self, batch, noise, strength):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().forecast(batch, noise, strength)[0].flatten(0, 1)

    def recurrent_base(self, frozen, ctx, delta, buttons, velocity):
        base, states = frozen[:2]
        return self.dynamics(states[::HORIZON], base.unflatten(0, (len(ctx), HORIZON)),
                             velocity, ctx[:, -1], delta[:, -HORIZON:],
                             buttons[:, -HORIZON:]).flatten(0, 1)

    def first_step_loss(self, batch, noise):
        # Use the real first sampler step. The target only enters the loss.
        predict, base, ctx, _, _, _ = self.prepare_sampler(batch, self.recurrent_base)
        sigma = base.new_full((len(base), 1, 1, 1), 5.)
        estimate = base + .75 * predict(5*noise, sigma)
        err = estimate - batch["target"].cuda().float().flatten(0, 1)
        low = F.avg_pool2d(err, 2)
        seq = low.unflatten(0, (len(ctx), HORIZON))
        return (err.abs().mean() + low.abs().mean() + .4*seq.diff(dim=1).abs().mean()
                + .4*seq[:, -1].abs().mean())

    @torch.no_grad()
    def sample(self, batch, noise, strength=.75):
        if hasattr(self, "detail"):
            source, ctx, delta, _, velocity = self.diffuse(batch, noise, strength, self.recurrent_base)
            return self.detail(source, ctx[:, -1], velocity, delta[:, -HORIZON:], detail_noise(noise))
        filtered, inputs, velocity = self.forecast(batch, noise, strength, transition=self.recurrent_base)
        if hasattr(self, "blend"):
            filtered = self.blend(inputs[0], filtered, inputs[2][:, 0], velocity, inputs[3][:, -HORIZON:])
        return filtered.flatten(0, 1)
