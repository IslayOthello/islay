"""Regression check for the trainer's global gradient clipping."""

import unittest

import torch

from train import clip_grad_norm_mps


class TrainTest(unittest.TestCase):
    def test_global_gradient_norm_matches_pytorch(self):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        for limit in (1.0, 20.0):
            grads = [torch.tensor([[3.0, -4.0]], device=device), torch.tensor([12.0], device=device)]
            actual = [torch.nn.Parameter(torch.zeros_like(grad)) for grad in grads]
            expected = [torch.nn.Parameter(torch.zeros_like(grad)) for grad in grads]
            for update, reference, grad in zip(actual, expected, grads):
                update.grad = grad.clone()
                reference.grad = grad.clone()
            torch.nn.utils.clip_grad_norm_(expected, limit)
            clip_grad_norm_mps(actual, limit)
            for update, reference in zip(actual, expected):
                torch.testing.assert_close(update.grad, reference.grad)


if __name__ == "__main__":
    unittest.main()
