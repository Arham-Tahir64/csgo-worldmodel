"""Motion loss and causal inference tests. No datasets or CUDA required."""
import unittest

import torch

from experiment_v27 import initialize, objective
from motion_v27 import sequence_loss
from video_v20 import ContinuousWorld
from correspondence import relation_loss
from experiment_v29 import actions_only, correspondence_loss


class MotionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        torch.set_num_threads(2)
        self.y = torch.randn(2, 8, 4, 16, 28)
        self.last = torch.randn_like(self.y[:, :1])

    def test_timing_and_direction(self):
        static = self.last.expand_as(self.y)
        self.assertEqual(float(sequence_loss(self.y, self.y, self.last)), 0.)
        for p in (static, self.y.roll(1, 1), 2*self.last-self.y, self.y[:, :1].expand_as(self.y)):
            self.assertGreater(float(sequence_loss(p, self.y, self.last)), 0.)
        self.assertGreater(float(sequence_loss(self.y, static, self.last)), 0.)

    def test_frozen_prediction_has_gradient(self):
        x = self.last.expand_as(self.y).clone().requires_grad_()
        sequence_loss(x, self.y, self.last).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.abs().sum((2, 3, 4)) > 0).all())

    def test_relations(self):
        self.assertEqual(float(relation_loss(self.y, self.y)), 0.)
        frozen = self.y[:, :1].expand_as(self.y).clone().requires_grad_()
        loss = relation_loss(frozen, self.y)
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(frozen.grad).all())
        self.assertGreater(float(frozen.grad.norm()), 0.)
        mask = torch.ones(2, 7)
        torch.testing.assert_close(relation_loss(frozen, self.y, mask), loss)
        self.assertEqual(float(relation_loss(frozen, self.y, mask*0)), 0.)

    def test_train_and_causality(self):
        net = initialize({"ema": ContinuousWorld().state_dict()})
        x = dict(context=torch.randn(2, 4, 4, 16, 28), buttons=torch.randint(2, (2, 8, 12)),
                 delta=torch.randn(2, 8, 2), weapon=torch.zeros(2, 8, dtype=torch.long))
        objective(net, x, self.y, None).backward()
        self.assertTrue(all(p.grad is None for m in (net.encoder, net.readout) for p in m.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad))
        with torch.no_grad():
            y = net(**x)
            x["delta"][:, 4:] += 45
            changed = net(**x)
            torch.testing.assert_close(y[:, :4], changed[:, :4], rtol=0, atol=0)
            self.assertFalse(torch.equal(y[:, 4:], changed[:, 4:]))

    def test_action_only(self):
        net = actions_only(dict(ema=ContinuousWorld().state_dict(), model_kind="video_v28", arm="joint"))
        x = dict(context=torch.randn(2, 4, 4, 16, 28), buttons=torch.randint(2, (2, 8, 12)),
                 delta=torch.randn(2, 8, 2), weapon=torch.zeros(2, 8, dtype=torch.long))
        correspondence_loss(net, x, self.y, None).backward()
        for name, param in net.named_parameters():
            self.assertEqual(name.startswith("action."), param.grad is not None)
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(float(param.grad.norm()), 0.)


if __name__ == "__main__":
    unittest.main()
