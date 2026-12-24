"""Real PyTorch trajectory integration for the streamed variance oracle."""
import math
import unittest
import torch

from isopleth.data.contracts import (
    BoundaryCondition, GridContract, PhysicalFamily, TrajectoryBatch, TrajectoryProvenance,
)
from isopleth.data.loaders import FieldNormalizer


class NormalizerIntegrationTests(unittest.TestCase):
    def test_near_constant_physical_depth_and_chunking(self):
        grid = GridContract(2, (2, 4), ((0., 1.), (0., 1.)),
                            (BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC), .1, .2)
        def batch(count, seed):
            values = torch.tensor([50.0 + (-1)**k/1024 for k in range(count*2*2*4)],
                                  dtype=torch.float32).reshape(count,2,2,4,1)
            provenance = [TrajectoryProvenance(str(seed+i), PhysicalFamily.SHALLOW_WATER,
                          "control", "1", 1, seed+i, {}, "2026-12-24", "float32")
                          for i in range(count)]
            return TrajectoryBatch(PhysicalFamily.SHALLOW_WATER, grid, ("h",), values,
                                   torch.tensor([0., .1]), provenance)
        small, wide = batch(1, 0), batch(3, 1)
        norm = FieldNormalizer.fit([small, wide])
        self.assertEqual(norm.stats.mean["h"], 50.0)
        self.assertAlmostEqual(norm.stats.std["h"], 1/1024, places=12)
        transformed = norm.transform(wide.values, ("h",))
        self.assertAlmostEqual(float(transformed.square().mean()), 1.0, places=6)
        self.assertTrue(torch.equal(norm.inverse_transform(transformed, ("h",)), wide.values))
