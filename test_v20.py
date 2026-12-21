"""Causality, action sensitivity and gradient checks without data or checkpoints."""
import unittest

import torch

from video_v20 import ContinuousWorld
from experiment_v21 import TimedWorld, ARMS
from video_v22 import Renderer
from experiment_v24 import LayoutWorld, build
from experiment_v25 import ordered_features
from experiment_v26 import load


class TestWorld(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        torch.set_num_threads(2)
        self.model = ContinuousWorld()
        self.b = dict(context=torch.randn(2, 4, 4, 16, 28), delta=torch.randn(2, 8, 2),
                      buttons=torch.randint(2, (2, 8, 12)), weapon=torch.randint(528, (2, 8)))

    @torch.no_grad()
    def test_future_controls(self):
        before = self.model(**self.b)
        for key in ("delta", "buttons", "weapon"):
            b = {k: v.clone() for k, v in self.b.items()}
            b[key][:, 4:] = 1
            after = self.model(**b)
            torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0, atol=0)
            self.assertGreater(float((before[:, 4]-after[:, 4]).abs().mean()), 1e-6)

    def test_gradients(self):
        for teacher in (True, False):
            self.model.zero_grad(set_to_none=True)
            target = torch.randn_like(self.model(**self.b))
            self.model.objective(self.b, target, teacher).backward()
            for p in self.model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_timing(self):
        b = dict(self.b, buttons=torch.randn(2, 8, 48))
        later = dict(b, buttons=b["buttons"].clone())
        later["buttons"][:, 5:, 12:] *= -1
        for arm in ARMS:
            torch.manual_seed(20)
            net = TimedWorld(arm)
            z = net(**b)
            if arm == "aggregate":
                first = z.detach()
            torch.testing.assert_close(z, first, rtol=0, atol=0)
            z.abs().mean().backward()
            self.assertGreater(float(net.timing.weight.grad.norm()), 0)
            with torch.no_grad():
                net.timing.weight.normal_(std=.1)
                a, c = net(**b), net(**later)
                torch.testing.assert_close(a[:, :5], c[:, :5], rtol=0, atol=0)
                self.assertEqual(torch.equal(a[:, 5:], c[:, 5:]), arm == "aggregate")

    def test_renderer(self):
        prepared = Renderer.prepare(self.model, self.b)
        noise = torch.randn(16, 4, 16, 28)
        later = noise.reshape(2, 8, 4, 16, 28).clone()
        later[:, 3:] *= -1
        for stochastic, temporal in ((True, None), (False, None), (True, True), (True, False)):
            net = Renderer(stochastic, temporal=temporal)
            with torch.no_grad():
                net.head.weight.normal_(std=.01)
                for link in getattr(net, "links", ()):
                    link.weight.normal_(std=.01)
            loss = net.objective(prepared, torch.randn_like(prepared[0]), noise, torch.ones(16, 1, 1, 1))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            a, c = net.sample(prepared, noise), net.sample(prepared, later.flatten(0, 1))
            torch.testing.assert_close(a[:, :3], c[:, :3], rtol=0, atol=0)
            self.assertEqual(torch.equal(a, c), not stochastic)
            if stochastic:
                early = noise.reshape(2, 8, 4, 16, 28).clone()
                early[:, 0] *= -1
                d = net.sample(prepared, early.flatten(0, 1))
                self.assertEqual(torch.equal(a[:, 1:], d[:, 1:]), not temporal)

    def test_layout(self):
        base = self.model(**self.b)
        for arm in ("free", "layout"):
            net = build(arm, {"ema": self.model.state_dict()})
            self.assertIsInstance(net, LayoutWorld)
            torch.testing.assert_close(net(**self.b), base, rtol=0, atol=0)
            net.objective(self.b, torch.randn_like(base)).backward()
            # The condition projection starts at zero. Only auxiliary supervision
            # can reach the predicted map on the very first backward pass.
            grad = net.plan[-1].weight.grad
            self.assertEqual(float(grad.norm()) > 0, arm == "layout")
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_feature_regions(self):
        x = torch.randn(2, 4, 16, 28, requires_grad=True)
        scores = ordered_features(x)
        within = x.reshape(2, 4, 2, 8, 2, 14).flip(-1).reshape_as(x)
        torch.testing.assert_close(ordered_features(within), scores)
        self.assertFalse(torch.equal(ordered_features(x.flip(-1)), scores))
        scores.abs().mean().backward()
        self.assertGreater(float(x.grad.abs().min()), 0.)

    @torch.no_grad()
    def test_memory(self):
        parent = {"ema": self.model.state_dict(), "model_kind": "video_v20"}
        first = load("evolving", parent)
        torch.testing.assert_close(self.model(**self.b), first(**self.b), atol=0, rtol=0)
        first.read[-1].weight.normal_(std=.02)
        other = load("observed", {"ema": first.state_dict(), "model_kind": "video_v26"})
        a, b = first(**self.b), other(**self.b)
        torch.testing.assert_close(a[:, :1], b[:, :1], atol=0, rtol=0)
        self.assertFalse(torch.equal(a[:, 1:], b[:, 1:]))
        later = dict(self.b, delta=self.b["delta"].clone())
        later["delta"][:, 4:] += 40
        torch.testing.assert_close(b[:, :4], other(**later)[:, :4], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
