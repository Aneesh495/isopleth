"""Representable finite-difference step and quadratic-stencil controls."""
import math
import unittest
import torch
# Initialize the data package first, as the application does; its eager
# generator/solver exports are otherwise order-sensitive.
import isopleth.data.contracts
from isopleth.inverse.gradient_checks import GradientVerificationSuite


class EffectiveStepTests(unittest.TestCase):
    def test_asymmetric_represented_step_recovers_quadratic_derivative(self):
        x = torch.tensor([2.0**52], dtype=torch.float64)
        origin = x.detach().clone()
        def objective(value):
            offset = value - origin
            return (3.0 * offset + 0.25 * offset**2).sum()
        result = GradientVerificationSuite.check_central_finite_difference(
            objective, x, epsilon=0.55, tolerance=1e-10)
        self.assertTrue(result.passed)
        self.assertAlmostEqual(result.fd_grad.item(), 3.0, places=13)
        self.assertEqual(result.min_effective_step, 0.5)
        self.assertEqual(result.max_effective_step, 1.0)
        self.assertEqual(result.asymmetric_coordinates, 1)

    def test_collapsed_stencil_cannot_certify_a_zero_gradient(self):
        x = torch.tensor([2.0**54], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "perturbation not representable"):
            GradientVerificationSuite.check_central_finite_difference(
                lambda value: ((value - x)**2).sum(), x, epsilon=0.1)
        for epsilon in (0.0, -1.0, math.inf, math.nan):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                GradientVerificationSuite.check_central_finite_difference(
                    lambda value: value.square().sum(), x, epsilon=epsilon)
