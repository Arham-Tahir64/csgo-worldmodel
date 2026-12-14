"""Causality, action sensitivity and gradient checks without data or checkpoints."""
import unittest

import torch

from video_v20 import ContinuousWorld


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


if __name__ == "__main__":
    unittest.main()
