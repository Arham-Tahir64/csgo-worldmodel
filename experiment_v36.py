"""Learn a local control response at every site of the 4x7 scene representation."""
from torch import nn

from experiment_v32 import run
from experiment_v34 import ControlledScene
from experiment_v35 import objective


class LocalScene(ControlledScene):
    def __init__(self):
        super().__init__(prefix=True)
        self.regions = nn.Sequential(nn.Linear(33, 128), nn.SiLU(), nn.Linear(128, 16*4*7),
                                     nn.Unflatten(-1, (16, 4, 7)), nn.SiLU(), nn.Conv2d(16, 192, 1))
        # Start from exactly V35's global modulation.
        nn.init.zeros_(self.regions[-1].weight)
        nn.init.zeros_(self.regions[-1].bias)

    def condition_scene(self, obs, inputs):
        gain_bias = self.modulate(inputs)[..., None, None]
        local = self.regions(inputs.flatten(0, 1)).unflatten(0, inputs.shape[:2])
        gain, bias = (gain_bias+local).chunk(2, 2)
        return obs[:, None]*(1+gain.tanh())+bias


def initialize(saved, arm):
    net = LocalScene()
    if saved["model_kind"] == "video_v31":
        missing, unexpected = net.load_state_dict(saved["ema"], strict=False)
        assert not unexpected and set(missing) == {k for k, p in net.named_parameters() if p.requires_grad}
    else:
        assert saved["model_kind"] == "video_v36" and saved["arm"] == arm
        net.load_state_dict(saved["ema"])
    return net


if __name__ == "__main__":
    run(36, ("local",), initialize, None, make_loss=objective)
