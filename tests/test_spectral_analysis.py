"""Tests for spatial spectral analysis, structure functions, and enstrophy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from isopleth.numerics.spectral_analysis import (
    AutocorrelationResult,
    EnstrophyDissipationAnalyzer2D,
    SpatialAutocorrelationAnalyzer,
    SpatialStructureFunctionAnalyzer,
    StructureFunctionResult,
)


def test_spatial_structure_function_analyzer() -> None:
    analyzer = SpatialStructureFunctionAnalyzer(domain_length=1.0)
    x = np.linspace(0.0, 1.0, 64, endpoint=False)
    u = np.sin(2.0 * np.pi * x)

    res = analyzer.compute_structure_functions_1d(u, orders=(1, 2))
    assert isinstance(res, StructureFunctionResult)
    assert len(res.separation_distances) > 0
    assert 1 in res.structure_functions
    assert 2 in res.structure_functions


def test_spatial_autocorrelation_analyzer() -> None:
    analyzer = SpatialAutocorrelationAnalyzer(domain_length=1.0)
    x = np.linspace(0.0, 1.0, 64, endpoint=False)
    u = np.cos(4.0 * np.pi * x)

    res = analyzer.compute_autocorrelation_1d(u)
    assert isinstance(res, AutocorrelationResult)
    assert res.autocorrelation[0] == pytest.approx(1.0, abs=1e-5)
    assert res.integral_length_scale >= 0.0
    assert res.taylor_microscale > 0.0


def test_enstrophy_dissipation_analyzer_2d() -> None:
    analyzer = EnstrophyDissipationAnalyzer2D(domain_length=1.0)
    ny, nx = 32, 32
    y, x = np.mgrid[0:1:32j, 0:1:32j]
    u = -np.sin(2.0 * np.pi * y)
    v = np.cos(2.0 * np.pi * x)

    metrics = analyzer.compute_vorticity_and_enstrophy(u, v, viscosity=1e-3)
    assert metrics["mean_enstrophy"] > 0.0
    assert metrics["peak_vorticity"] > 0.0
    assert metrics["palinstrophy"] > 0.0
    assert metrics["enstrophy_dissipation_rate"] > 0.0


@pytest.mark.parametrize("n", [128, 255, 1024])
@pytest.mark.parametrize("kind", ["random", "wave", "periodic", "constant", "offset", "near-periodic"])
def test_second_order_fft_matches_literal_curve_and_slope(n, kind):
    rng = np.random.default_rng(2401)
    x = np.arange(n, dtype=np.float64)
    if kind == "random":
        rows = rng.normal(size=(2, n))
    elif kind == "constant":
        rows = np.broadcast_to([[7.0], [-3.0]], (2, n)).copy()
    elif kind in ("periodic", "near-periodic"):
        rows = np.stack([np.sin(2*np.pi*(x % 8)/8 + b) for b in (0.0, 0.7)])
        if kind == "near-periodic":
            rows += rng.normal(scale=1e-7, size=rows.shape)
    else:
        rows = np.stack([np.sin(2*np.pi*x/n + b) for b in (0.0, 0.7)])
        if kind == "offset":
            rows += 1e12

    analyzer = SpatialStructureFunctionAnalyzer(domain_length=3.0)
    literal = analyzer.compute_structure_functions_1d(rows, orders=(1, 2))
    fast = analyzer.compute_structure_functions_1d(rows, orders=(2,))
    np.testing.assert_array_equal(fast.separation_distances, literal.separation_distances)
    np.testing.assert_allclose(fast.structure_functions[2], literal.structure_functions[2],
                               rtol=1e-10, atol=0.0)
    assert fast.scaling_exponents[2] == pytest.approx(literal.scaling_exponents[2], abs=1e-10)


def test_second_order_fft_reduces_literal_work_without_hiding_periodic_zeros(monkeypatch):
    n = 1024
    rng = np.random.default_rng(88)
    rows = rng.normal(size=(2, n))
    periodic = np.tile(np.arange(8, dtype=np.float64), n // 8)[None, :]
    analyzer = SpatialStructureFunctionAnalyzer()
    original_roll = np.roll
    calls = []

    def counted_roll(*args, **kwargs):
        calls.append(kwargs["shift"])
        return original_roll(*args, **kwargs)

    monkeypatch.setattr(np, "roll", counted_roll)
    result = analyzer.compute_structure_functions_1d(rows, orders=(2,))
    assert len(calls) == 0
    assert np.all(result.structure_functions[2] > 0.0)
    repeated = analyzer.compute_structure_functions_1d(periodic, orders=(2,))
    assert len(calls) == n // 16
    assert np.all(repeated.structure_functions[2][7::8] == 0.0)
    calls.clear()
    analyzer.compute_structure_functions_1d(rows[:, :32], orders=(2,))
    assert len(calls) == 16
    calls.clear()
    analyzer.compute_structure_functions_1d(rows, orders=(1, 2))
    assert len(calls) == n // 2
    calls.clear()
    analyzer.compute_structure_functions_1d(torch.tensor(rows, dtype=torch.float32), orders=(2,))
    assert len(calls) == n // 2


def test_second_order_fft_native_workload():
    # Timing is diagnostic only; exact complete-curve equivalence is the gate.
    import statistics
    import time

    rng = np.random.default_rng(55)
    analyzer = SpatialStructureFunctionAnalyzer()
    for kind, rows in (
        ("random", rng.normal(size=(2, 4096))),
        ("repeated", np.tile(np.arange(8, dtype=np.float64), 512)[None, :]),
        ("small", rng.normal(size=(2, 32))),
    ):
        def literal():
            lags = np.arange(1, rows.shape[-1] // 2 + 1)
            return np.array([np.mean(np.abs(np.roll(rows, -k, axis=-1) - rows)**2)
                             for k in lags])

        def optimized():
            return analyzer.compute_structure_functions_1d(rows, orders=(2,)).structure_functions[2]

        np.testing.assert_allclose(optimized(), literal(), rtol=1e-10, atol=0.0)
        elapsed = [[], []]
        for rep in range(4):
            funcs = (literal, optimized)
            for idx in ((0, 1) if rep % 2 == 0 else (1, 0)):
                start = time.perf_counter()
                funcs[idx]()
                elapsed[idx].append((time.perf_counter() - start) * 1000)
        print(f"S2 native {kind} n={rows.shape[-1]} "
              f"literal_ms={statistics.median(elapsed[0]):.3f} "
              f"guarded_ms={statistics.median(elapsed[1]):.3f}")
