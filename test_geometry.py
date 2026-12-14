"""Check frozen initialization, prefix conditioning and target-free causality."""
import unittest

import torch

from experiment_v32 import objective
from video_v20 import ContinuousWorld
from video_v32 import initialize, spatial_loss
from experiment_v34 import initialize as controlled
from experiment_v35 import temporal
from experiment_v36 import initialize as local


class TestGeometry(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(32)
        self.parent = ContinuousWorld()
        self.saved = {"model_kind": "video_v31", "ema": self.parent.state_dict()}
        self.x = dict(context=torch.randn(2, 4, 4, 16, 28), delta=torch.randn(2, 8, 2),
                      buttons=torch.randint(2, (2, 8, 12)), weapon=torch.zeros(2, 8, dtype=torch.long))

    def test_start_and_gradients(self):
        for arm in ("instant", "prefix"):
            net = initialize(self.saved, arm)
            torch.testing.assert_close(net(**self.x), self.parent(**self.x), rtol=0, atol=0)
            y = torch.randn(2, 8, 4, 16, 28)
            objective(net, self.x, y, None).backward()
            self.assertGreater(float(net.inject.weight.grad.norm()), 0)
            self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
            self.assertLess(float(spatial_loss(y, y)), .00001)

    def test_layout_motion(self):
        t = torch.randn(2, 8, 202)
        p = torch.zeros_like(t, requires_grad=True)
        self.assertEqual(temporal(t, t).item(), 0.)
        self.assertLess(temporal(t+1, t).item(), 1e-10)
        self.assertLess(temporal(p, t).item(), temporal(-t, t).item())
        temporal(p, t).backward()
        self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)

    def test_local_scene(self):
        torch.manual_seed(32)
        ref = controlled(self.saved, "temporal")
        torch.manual_seed(32)
        model = local(self.saved, "local")
        def memory(net):
            return net.prepare_memory(self.x["context"], self.x["delta"], self.x["buttons"])
        torch.testing.assert_close(memory(ref), memory(model), atol=0, rtol=0)
        memory(model).square().mean().backward()
        self.assertGreater(model.regions[-1].weight.grad.norm().item(), 0)
        with torch.no_grad():
            model.regions[-1].weight.normal_(std=.1)
            model.inject.weight.normal_(std=.05)
            out = model(**self.x)
            self.x["delta"][:, 4:] += 10
            changed = model(**self.x)
            torch.testing.assert_close(out[:, :4], changed[:, :4], rtol=0, atol=0)
            self.assertFalse(torch.equal(out[:, 4:], changed[:, 4:]))

    def test_controlled_start(self):
        model = controlled(self.saved, "protected")
        torch.testing.assert_close(model(**self.x), self.parent(**self.x), rtol=0, atol=0)
        with torch.no_grad():
            model.inject.weight.normal_(std=.05)
        y = model(**self.x)
        future = dict(self.x, buttons=self.x["buttons"].clone())
        future["buttons"][:, 3:] = 1-future["buttons"][:, 3:]
        changed = model(**future)
        torch.testing.assert_close(y[:, :3], changed[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(y[:, 3:], changed[:, 3:]))
        y.abs().mean().backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertTrue(torch.isfinite(p.grad).all(), name)

    @torch.no_grad()
    def test_causal_memory(self):
        for arm in ("instant", "prefix"):
            net = initialize(self.saved, arm)
            net.inject.weight.normal_(std=.03)
            changed = dict(self.x, delta=self.x["delta"].clone())
            changed["delta"][:, 4] += 30
            def memory(b):
                return net.prepare_memory(b["context"], b["delta"], b["buttons"])
            a, b = memory(self.x), memory(changed)
            torch.testing.assert_close(a[:, :4], b[:, :4], atol=0, rtol=0)
            self.assertEqual(torch.equal(a[:, 5:], b[:, 5:]), arm == "instant")
            torch.testing.assert_close(net(**self.x)[:, :4], net(**changed)[:, :4], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
