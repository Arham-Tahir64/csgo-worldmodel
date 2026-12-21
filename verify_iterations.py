"""GPU checks on trained V19–V26 checkpoints using the documented training seeds."""
import torch

from cache_v4 import digest
from cache_v13 import BASE
from experiment_v21 import ARMS, Controls, TimedWorld
from experiment_v24 import LayoutWorld
from screen import validation
from train_v19 import features
from train_v20 import inputs, checkpoint, ContinuousWorld
from video_v3 import video_comparison
from video_v22 import Renderer
from video_v26 import SceneMemory


@torch.no_grad()
def verify():
    torch.manual_seed(91)
    batch = next(validation())
    old = video_comparison(torch.load(BASE, weights_only=True, map_location="cpu"))[0].parent.world
    a = features(old, batch)
    b = features(old, dict(batch, target=-batch["target"]))
    torch.testing.assert_close(a["D"], b["D"], rtol=0, atol=0)
    assert not torch.equal(a["C"], b["C"])
    print("V19: D invariant to changed targets, C sensitive as expected")

    def load(net, name, version):
        seed = version if version >= 24 else 20
        saved = torch.load(checkpoint(name, seed, version), weights_only=True, map_location="cpu")
        if version >= 22:
            assert saved["parent"] == digest(checkpoint("direct", 20))
        net.load_state_dict(saved["ema"])
        return net.cuda().eval()

    def check(name, net, raw):
        x = {k: v.cuda() for k, v in raw.items()}
        noisy = torch.randn(len(x["context"])*8, 4, 16, 28, device="cuda")
        altered = noisy.unflatten(0, (-1, 8)).clone()
        altered[:, 4:].neg_()
        late = dict(x, delta=x["delta"].clone())
        late["delta"][:, 4:, 0] += 60
        def run(b, noise):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if isinstance(net, Renderer):
                    cond = net.prepare(world, b)
                    return cond[0]+net.sample(cond, noise)
                return net(**b)
        original = run(x, noisy)
        assert torch.isfinite(original).all()
        other = run(late, noisy)
        torch.testing.assert_close(original[:, :4], other[:, :4], rtol=0, atol=0)
        assert not torch.equal(original[:, 4:], other[:, 4:])
        if isinstance(net, Renderer) and net.stochastic:
            sample = run(x, altered.flatten(0, 1))
            torch.testing.assert_close(original[:, :4], sample[:, :4], rtol=0, atol=0)
            assert not torch.equal(original[:, 4:], sample[:, 4:])
        print(name, "passed", flush=True)

    world = load(ContinuousWorld(), "direct", 20)
    x = inputs(batch)
    check("direct", world, x)
    check("teacher", load(ContinuousWorld(), "teacher", 20), x)
    timed = Controls()(batch)
    for name in ARMS:
        check(name, load(TimedWorld(name), name, 21), timed)
    for name in ("deterministic", "diffusion"):
        check(name, load(Renderer(name == "diffusion"), name, 22), x)
    for name in ("local", "temporal"):
        check(name, load(Renderer(True, temporal=name == "temporal"), name, 23), x)
    for name in ("free", "layout"):
        check(name, load(LayoutWorld(name == "layout"), name, 24), x)
    for name in ("plain", "distribution"):
        check(name, load(ContinuousWorld(), name, 25), x)
    for name in ("evolving", "observed"):
        check(name, load(SceneMemory(name == "observed"), name, 26), x)


if __name__ == "__main__":
    verify()
