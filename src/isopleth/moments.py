"""Merge centered moments in bounded memory, without subtracting raw squares."""
from __future__ import annotations

import numpy as np


class FieldMoments:
    """Population moments in coordinates relative to the first observed value.

    Batch M2 statistics merge via the parallel variance identity. Keeping
    coordinates relative to a fixed origin avoids losing the small differences
    again when combining means near a large common offset.
    """

    def __init__(self) -> None:
        self.count = 0
        self._origin = 0.0
        self._mean_delta = 0.0
        self._m2 = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("field moments require nonempty finite values")
        origin = self._origin if self.count else float(values[0])
        shifted = values - origin
        chunk_mean = float(np.mean(shifted))
        chunk_m2 = float(np.sum((shifted - chunk_mean) ** 2))
        count = self.count + values.size
        delta = chunk_mean - self._mean_delta
        mean_delta = self._mean_delta + delta * (values.size / count)
        m2 = self._m2 + chunk_m2 + delta * delta * (self.count * (values.size / count))
        if not np.isfinite(mean_delta) or not np.isfinite(m2):
            raise ValueError("field moments exceed finite numerical range")
        self._origin = origin
        self._mean_delta = mean_delta
        self._m2 = m2
        self.count = count
        self.minimum = min(self.minimum, float(np.min(values)))
        self.maximum = max(self.maximum, float(np.max(values)))

    @property
    def mean(self) -> float:
        if not self.count:
            raise ValueError("no observed field moments")
        return self._origin + self._mean_delta

    @property
    def variance(self) -> float:
        if not self.count:
            raise ValueError("no observed field moments")
        return self._m2 / self.count
