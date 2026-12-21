"""Route scene features through V31 control conditioning and test temporal preservation."""
import torch
from torch.nn import functional as F

from correspondence import relation_loss
from experiment_v25 import build
from experiment_v32 import BASE, run
from experiment_v33 import criterion
from video_v32 import SceneWorld


class ControlledScene(SceneWorld):
    def condition_transition(self, x, gain, bias, state, observed, memory):
        return F.silu((x+self.inject(memory))*(1+gain.tanh())+bias)


def initialize(saved, arm):
    net = ControlledScene(prefix=True)
    if saved["model_kind"] == "video_v31":
        missing, unexpected = net.load_state_dict(saved["ema"], strict=False)
        assert not unexpected and set(missing) == {k for k, p in net.named_parameters() if p.requires_grad}
    else:
        assert saved["model_kind"] in ("video_v34", "video_v35") and saved["arm"] == arm
        net.load_state_dict(saved["ema"])
    return net


def make_loss(arm, temporal=None):
    if arm == "before":
        return criterion(arm)
    teacher = build(torch.load(BASE, map_location="cpu", weights_only=True)).cuda().eval().requires_grad_(False)

    def protect(net, x, pred, a, t):
        def features(z):
            z = torch.cat((x["context"][:, -1:].float(), z), 1)
            return net.encoder(z.flatten(0, 1)).unflatten(0, z.shape[:2]).float()
        with torch.no_grad():
            reference = features(teacher(**x))
        # Preserve relative movements of scene features, allowing the layout itself to change.
        weights = (x["delta"][..., 0].abs()/8).clamp(.05, 1.)
        response = relation_loss(features(pred), reference, weights)
        late = (1-F.cosine_similarity(a, t, dim=1)).reshape(len(pred), -1)[:, 4:].mean()
        loss = .45*response+.4*late
        if temporal is not None:
            loss = loss+temporal(a.unflatten(0, pred.shape[:2]), t.unflatten(0, pred.shape[:2]))
        return loss

    return criterion(arm, protect=protect)


if __name__ == "__main__":
    run(34, ("before", "protected"), initialize, None, make_loss=make_loss)
