"""Regression tests for gradient-check argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("epsilon", ["0", "-1e-5", "nan", "inf"])
def test_gradient_check_rejects_invalid_epsilon(epsilon):
    result = CliRunner().invoke(main, ["gradient-check", "--epsilon", epsilon])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive finite perturbation" in result.output
    assert "Passed" not in result.output


@pytest.mark.parametrize("n_cells", ["0", "-3"])
def test_gradient_check_rejects_nonpositive_grid(n_cells):
    result = CliRunner().invoke(main, ["gradient-check", "--n-cells", n_cells])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive grid size" in result.output
    assert "Traceback" not in result.output


def test_gradient_check_still_runs_with_valid_arguments():
    result = CliRunner().invoke(main, ["gradient-check"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Passed: True" in result.output
