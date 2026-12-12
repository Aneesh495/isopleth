"""Regression tests for rollout argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("steps", ["0", "-3"])
def test_rollout_rejects_nonpositive_steps(steps):
    result = CliRunner().invoke(main, ["rollout", "--model", "fno", "--steps", steps])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive number of steps" in result.output
    assert "Steps Completed" not in result.output


@pytest.mark.parametrize("n_cells", ["0", "-4"])
def test_rollout_rejects_nonpositive_grid(n_cells):
    result = CliRunner().invoke(main, ["rollout", "--model", "fno", "--steps", "2", "--n-cells", n_cells])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive grid size" in result.output
    assert "Traceback" not in result.output


def test_rollout_still_runs_with_valid_arguments():
    result = CliRunner().invoke(main, ["rollout", "--model", "fno", "--steps", "2", "--n-cells", "16"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Steps Completed: 2" in result.output
