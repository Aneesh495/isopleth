"""Regression tests for cross-res argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("steps", ["0", "-2"])
def test_cross_res_rejects_nonpositive_steps(steps):
    result = CliRunner().invoke(main, ["cross-res", "--steps", steps])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive number of steps" in result.output
    assert "L2 Relative Error" not in result.output


@pytest.mark.parametrize(
    "option,value",
    [("--source-res", "0"), ("--source-res", "-4"), ("--target-res", "0"), ("--target-res", "-8")],
)
def test_cross_res_rejects_nonpositive_resolution(option, value):
    result = CliRunner().invoke(main, ["cross-res", option, value])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "positive" in result.output and "resolution" in result.output
    assert "Traceback" not in result.output


def test_cross_res_still_runs_with_valid_arguments():
    result = CliRunner().invoke(main, ["cross-res", "--source-res", "16", "--target-res", "32", "--steps", "2"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "L2 Relative Error" in result.output
