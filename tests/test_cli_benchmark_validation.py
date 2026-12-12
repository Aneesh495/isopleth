"""Regression tests for benchmark grid-size validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("n_cells", ["0", "1", "-2"])
def test_benchmark_rejects_too_small_grid(n_cells):
    result = CliRunner().invoke(main, ["benchmark", "--n-cells", n_cells])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "grid size of at least 2" in result.output
    assert "Traceback" not in result.output


def test_benchmark_still_runs_with_valid_grid():
    result = CliRunner().invoke(main, ["benchmark", "--n-cells", "16"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Total Model Parameters" in result.output
